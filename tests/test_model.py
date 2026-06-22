"""
Tests for src/model.py

Covers:
  - compute_metrics       : correct MAE/RMSE/MAPE calculation
  - BaselineModel         : lag-based predictions, evaluate method
  - XGBoostModel          : train / predict / feature_importance / save / load
  - ModelRegistry         : train_all, predict_full, load_models, metrics_df
"""

import sys
import pickle
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data_pipeline import generate_synthetic_data, preprocess
from src.features import build_features, get_feature_cols
from src.model import (
    compute_metrics,
    BaselineModel,
    XGBoostModel,
    ModelRegistry,
)


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures (small dataset so tests run fast)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def small_featured_df():
    raw  = generate_synthetic_data(start="2024-01-01", end="2024-06-30", seed=42)
    proc = preprocess(raw)
    return build_features(proc)


@pytest.fixture(scope="module")
def demand_feats(small_featured_df):
    cols = get_feature_cols("demand")
    return [c for c in cols if c in small_featured_df.columns]


@pytest.fixture(scope="module")
def wind_feats(small_featured_df):
    cols = get_feature_cols("wind")
    return [c for c in cols if c in small_featured_df.columns]


@pytest.fixture(scope="module")
def trained_demand_model(small_featured_df, demand_feats):
    m = XGBoostModel("demand", params={
        "n_estimators": 50,   # fast for tests
        "learning_rate": 0.1,
        "max_depth": 3,
        "random_state": 42,
        "n_jobs": 1,
        "objective": "reg:squarederror",
    })
    m.train(small_featured_df, demand_feats, test_size=0.15)
    return m


@pytest.fixture(scope="module")
def trained_registry(small_featured_df, demand_feats, wind_feats):
    fast_params = {
        "n_estimators": 50,
        "learning_rate": 0.1,
        "max_depth": 3,
        "random_state": 42,
        "n_jobs": 1,
        "objective": "reg:squarederror",
    }
    reg = ModelRegistry()
    reg.demand_model = XGBoostModel("demand", params=fast_params)
    reg.wind_model   = XGBoostModel("wind",   params=fast_params)
    reg.demand_model.train(small_featured_df, demand_feats, test_size=0.15)
    reg.wind_model.train(small_featured_df, wind_feats,    test_size=0.15)
    reg.metrics = {
        "demand": {"XGBoost": {"MAE": 100, "RMSE": 150, "MAPE_pct": 1.5}},
        "wind":   {"XGBoost": {"MAE":  50, "RMSE":  80, "MAPE_pct": 5.0}},
    }
    return reg


# ══════════════════════════════════════════════════════════════════════════════
# compute_metrics
# ══════════════════════════════════════════════════════════════════════════════

class TestComputeMetrics:

    def test_perfect_prediction(self):
        y = np.array([100.0, 200.0, 300.0])
        m = compute_metrics(y, y)
        assert m["MAE"]  == 0.0
        assert m["RMSE"] == 0.0
        assert m["MAPE_pct"] == 0.0

    def test_keys_present(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 3.1])
        m = compute_metrics(y_true, y_pred)
        assert set(m.keys()) == {"MAE", "RMSE", "MAPE_pct"}

    def test_mae_positive(self):
        y_true = np.array([10.0, 20.0])
        y_pred = np.array([12.0, 18.0])
        m = compute_metrics(y_true, y_pred)
        assert m["MAE"] > 0

    def test_rmse_geq_mae(self):
        y_true = np.random.default_rng(0).normal(100, 10, 100)
        y_pred = y_true + np.random.default_rng(1).normal(0, 5, 100)
        m = compute_metrics(y_true, y_pred)
        assert m["RMSE"] >= m["MAE"]

    def test_mape_ignores_zero_targets(self):
        """Rows with y_true == 0 should be excluded from MAPE."""
        y_true = np.array([0.0, 10.0, 20.0])
        y_pred = np.array([5.0, 11.0, 19.0])
        m = compute_metrics(y_true, y_pred)
        # Only two valid rows: (10→11): 10%, (20→19): 5% → mean 7.5%
        assert abs(m["MAPE_pct"] - 7.5) < 0.1

    def test_returns_rounded_values(self):
        y = np.ones(10)
        m = compute_metrics(y, y)
        for v in m.values():
            assert isinstance(v, float)


# ══════════════════════════════════════════════════════════════════════════════
# BaselineModel
# ══════════════════════════════════════════════════════════════════════════════

class TestBaselineModel:

    def test_predict_returns_series(self, small_featured_df):
        bm = BaselineModel(lag_hours=24)
        preds = bm.predict(small_featured_df, "demand")
        assert isinstance(preds, pd.Series)

    def test_predict_same_length(self, small_featured_df):
        bm = BaselineModel(lag_hours=24)
        preds = bm.predict(small_featured_df, "demand")
        assert len(preds) == len(small_featured_df)

    def test_predict_24h_lag_correct_values(self, small_featured_df):
        bm = BaselineModel(lag_hours=24)
        preds = bm.predict(small_featured_df, "demand")
        # After the first 24 rows, prediction should equal demand shifted 24h
        expected_at_25 = small_featured_df["demand"].iloc[0]
        actual_at_25   = preds.iloc[24]
        assert abs(actual_at_25 - expected_at_25) < 1e-6

    def test_predict_fills_nans(self, small_featured_df):
        bm = BaselineModel(lag_hours=24)
        preds = bm.predict(small_featured_df, "demand")
        assert preds.isna().sum() == 0, "No NaN values should remain"

    def test_evaluate_returns_dict(self, small_featured_df):
        bm = BaselineModel(lag_hours=24)
        test_start = str(small_featured_df.index[int(len(small_featured_df) * 0.8)])
        result = bm.evaluate(small_featured_df, "demand", test_start)
        assert isinstance(result, dict)
        assert set(result.keys()) == {"MAE", "RMSE", "MAPE_pct"}

    def test_evaluate_mae_positive(self, small_featured_df):
        bm = BaselineModel(lag_hours=24)
        test_start = str(small_featured_df.index[int(len(small_featured_df) * 0.8)])
        result = bm.evaluate(small_featured_df, "demand", test_start)
        assert result["MAE"] >= 0


# ══════════════════════════════════════════════════════════════════════════════
# XGBoostModel
# ══════════════════════════════════════════════════════════════════════════════

class TestXGBoostModel:

    def test_train_sets_is_trained(self, trained_demand_model):
        assert trained_demand_model.is_trained is True

    def test_train_returns_metrics_and_test_df(self, small_featured_df, demand_feats):
        m = XGBoostModel("demand", params={
            "n_estimators": 20, "learning_rate": 0.1, "max_depth": 3,
            "random_state": 0, "n_jobs": 1, "objective": "reg:squarederror",
        })
        metrics, test_df = m.train(small_featured_df, demand_feats, test_size=0.1)
        assert isinstance(metrics, dict)
        assert "MAE" in metrics
        assert isinstance(test_df, pd.DataFrame)

    def test_train_records_feature_list(self, trained_demand_model):
        assert trained_demand_model.features is not None
        assert len(trained_demand_model.features) > 0

    def test_predict_returns_ndarray(self, trained_demand_model, small_featured_df):
        preds = trained_demand_model.predict(small_featured_df)
        assert isinstance(preds, np.ndarray)

    def test_predict_same_length(self, trained_demand_model, small_featured_df):
        preds = trained_demand_model.predict(small_featured_df)
        assert len(preds) == len(small_featured_df)

    def test_predict_non_negative(self, trained_demand_model, small_featured_df):
        """Raw XGBoost may produce small negatives; the clipping is done in predict_full."""
        preds = trained_demand_model.predict(small_featured_df)
        # At least most predictions should be positive
        assert (preds > 0).mean() > 0.90

    def test_predict_before_train_raises(self, small_featured_df, demand_feats):
        m = XGBoostModel("demand")
        with pytest.raises(RuntimeError, match="must be trained"):
            m.predict(small_featured_df)

    def test_feature_importance_returns_df(self, trained_demand_model):
        fi = trained_demand_model.feature_importance(top_n=10)
        assert isinstance(fi, pd.DataFrame)
        assert "feature" in fi.columns
        assert "importance" in fi.columns
        assert len(fi) == 10

    def test_feature_importance_sorted_descending(self, trained_demand_model):
        fi = trained_demand_model.feature_importance(top_n=15)
        assert fi["importance"].is_monotonic_decreasing

    def test_feature_importance_before_train_raises(self):
        m = XGBoostModel("demand")
        with pytest.raises(RuntimeError, match="Train the model"):
            m.feature_importance()

    def test_save_and_load_roundtrip(self, trained_demand_model, small_featured_df, tmp_path, monkeypatch):
        # Redirect MODEL_DIR to tmp
        monkeypatch.setattr("src.model.MODEL_DIR", tmp_path)
        trained_demand_model.save()
        loaded = XGBoostModel.load("demand")
        assert loaded.is_trained is True
        preds_orig   = trained_demand_model.predict(small_featured_df)
        preds_loaded = loaded.predict(small_featured_df)
        np.testing.assert_allclose(preds_orig, preds_loaded, rtol=1e-5)


# ══════════════════════════════════════════════════════════════════════════════
# ModelRegistry
# ══════════════════════════════════════════════════════════════════════════════

class TestModelRegistry:

    def test_predict_full_returns_df(self, trained_registry, small_featured_df):
        out = trained_registry.predict_full(small_featured_df)
        assert isinstance(out, pd.DataFrame)

    def test_predict_full_adds_demand_pred(self, trained_registry, small_featured_df):
        out = trained_registry.predict_full(small_featured_df)
        assert "demand_pred" in out.columns

    def test_predict_full_adds_wind_pred(self, trained_registry, small_featured_df):
        out = trained_registry.predict_full(small_featured_df)
        assert "wind_pred" in out.columns

    def test_predict_full_adds_baselines(self, trained_registry, small_featured_df):
        out = trained_registry.predict_full(small_featured_df)
        assert "demand_baseline" in out.columns
        assert "wind_baseline" in out.columns

    def test_demand_pred_clipped_non_negative(self, trained_registry, small_featured_df):
        out = trained_registry.predict_full(small_featured_df)
        assert (out["demand_pred"].dropna() >= 0).all()

    def test_wind_pred_clipped_non_negative(self, trained_registry, small_featured_df):
        out = trained_registry.predict_full(small_featured_df)
        assert (out["wind_pred"].dropna() >= 0).all()

    def test_metrics_df_returns_dataframe(self, trained_registry):
        df = trained_registry.metrics_df()
        assert isinstance(df, pd.DataFrame)
        assert "Target" in df.columns
        assert "Model" in df.columns

    def test_predict_full_no_untrained_raises(self, small_featured_df):
        """predict_full with untrained models should gracefully return NaN columns."""
        reg = ModelRegistry()  # no trained models
        out = reg.predict_full(small_featured_df)
        assert "demand_pred" in out.columns
        assert out["demand_pred"].isna().all()

    def test_load_models_handles_missing_files(self, tmp_path, monkeypatch):
        """load_models should not crash if model files are absent."""
        monkeypatch.setattr("src.model.MODEL_DIR", tmp_path)
        reg = ModelRegistry()
        reg.load_models()  # should not raise
        assert reg.demand_model is None
        assert reg.wind_model is None
