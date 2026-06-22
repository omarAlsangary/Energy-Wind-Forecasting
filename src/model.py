"""
ML Model Training & Prediction for Energy Demand & Wind Forecasting.

Models:
  - BaselineModel  : 24-hour lag (naive / seasonal naïve)
  - XGBoostModel   : XGBoost regressor with cross-validated hyperparameters
  - ModelRegistry  : thin wrapper to train/load/predict for demand and wind

Evaluation metrics: MAE, RMSE, MAPE
"""

import json
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

import warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
MODEL_DIR = Path(__file__).parent.parent / "data" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# Utility: metrics
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return MAE, RMSE, and MAPE."""
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE_pct": round(mape, 2)}


# ──────────────────────────────────────────────────────────────────────────────
# Baseline: 24 h seasonal naïve
# ──────────────────────────────────────────────────────────────────────────────

class BaselineModel:
    """
    Seasonal naïve baseline: predict the value from the same hour yesterday.
    Can optionally blend with a 7-day lag for a more robust benchmark.
    """

    def __init__(self, lag_hours: int = 24):
        self.lag_hours = lag_hours
        self.name = f"Baseline (lag {lag_hours}h)"

    def predict(self, df: pd.DataFrame, target: str) -> pd.Series:
        """Return shifted target column as baseline predictions."""
        preds = df[target].shift(self.lag_hours)
        # Fallback for the first `lag_hours` rows: use the global median
        median_val = df[target].median()
        preds = preds.fillna(median_val)
        return preds.rename(f"{target}_baseline")

    def evaluate(self, df: pd.DataFrame, target: str, test_start: str) -> Dict:
        preds = self.predict(df, target)
        mask  = df.index >= test_start
        y_true = df.loc[mask, target].values
        y_pred = preds.loc[mask].values
        return compute_metrics(y_true, y_pred)


# ──────────────────────────────────────────────────────────────────────────────
# XGBoost model
# ──────────────────────────────────────────────────────────────────────────────

XGB_PARAMS = {
    "n_estimators":     800,
    "learning_rate":    0.05,
    "max_depth":        6,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "random_state":     42,
    "n_jobs":          -1,
    "objective":       "reg:squarederror",
    "eval_metric":     "rmse",
}


class XGBoostModel:
    """
    XGBoost regressor wrapper with time-series train / test split logic
    and optional feature importance reporting.
    """

    def __init__(self, target: str, params: Optional[Dict] = None):
        self.target   = target
        self.params   = params or XGB_PARAMS
        self.model    = xgb.XGBRegressor(**self.params)
        self.scaler   = StandardScaler()
        self.features : Optional[list] = None
        self.is_trained = False
        self.name     = f"XGBoost ({target})"

    # ── training ──────────────────────────────────────────────────────────────
    def train(
        self,
        df: pd.DataFrame,
        feature_cols: list,
        test_size: float = 0.15,
        early_stopping_rounds: int = 50,
    ) -> Tuple[Dict, pd.DataFrame]:
        """
        Time-series split train/test.

        Returns
        -------
        metrics  : dict with MAE, RMSE, MAPE on test set
        test_df  : test-set DataFrame with actual & predicted columns
        """
        self.features = [c for c in feature_cols if c in df.columns]
        df_clean = df[self.features + [self.target]].dropna()

        split_idx = int(len(df_clean) * (1 - test_size))
        train = df_clean.iloc[:split_idx]
        test  = df_clean.iloc[split_idx:]

        X_train = train[self.features].values
        y_train = train[self.target].values
        X_test  = test[self.features].values
        y_test  = test[self.target].values

        # Scale
        X_train_sc = self.scaler.fit_transform(X_train)
        X_test_sc  = self.scaler.transform(X_test)

        self.model.fit(
            X_train_sc, y_train,
            eval_set=[(X_test_sc, y_test)],
            verbose=False,
        )

        y_pred = self.model.predict(X_test_sc)

        metrics = compute_metrics(y_test, y_pred)
        print(f"[model] {self.name} → Test metrics: {metrics}")

        self.is_trained = True

        test_df = test[[self.target]].copy()
        test_df[f"{self.target}_xgb_pred"] = y_pred

        return metrics, test_df

    # ── inference ─────────────────────────────────────────────────────────────
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Run inference on any DataFrame that contains the training features."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before predicting.")
        feats = [c for c in self.features if c in df.columns]
        X = self.scaler.transform(df[feats].fillna(0).values)
        return self.model.predict(X)

    # ── feature importance ────────────────────────────────────────────────────
    def feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Return a DataFrame with feature importances (gain-based)."""
        if not self.is_trained:
            raise RuntimeError("Train the model first.")
        imp = self.model.feature_importances_
        fi  = pd.DataFrame({"feature": self.features, "importance": imp})
        return fi.nlargest(top_n, "importance").reset_index(drop=True)

    # ── persistence ───────────────────────────────────────────────────────────
    def save(self, name: Optional[str] = None) -> Path:
        fname = name or f"xgb_{self.target}.pkl"
        path  = MODEL_DIR / fname
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[model] Saved {self.name} → {path}")
        return path

    @classmethod
    def load(cls, target: str, name: Optional[str] = None) -> "XGBoostModel":
        fname = name or f"xgb_{target}.pkl"
        path  = MODEL_DIR / fname
        with open(path, "rb") as f:
            obj = pickle.load(f)
        print(f"[model] Loaded model from {path}")
        return obj


# ──────────────────────────────────────────────────────────────────────────────
# ModelRegistry — orchestrates both targets
# ──────────────────────────────────────────────────────────────────────────────

class ModelRegistry:
    """
    High-level coordinator that trains demand and wind models and
    attaches all predictions back to the master DataFrame.
    """

    def __init__(self):
        self.demand_model  : Optional[XGBoostModel] = None
        self.wind_model    : Optional[XGBoostModel] = None
        self.baseline      = BaselineModel(lag_hours=24)
        self.metrics       : Dict[str, Dict] = {}

    def train_all(
        self,
        df: pd.DataFrame,
        demand_features: list,
        wind_features: list,
        test_size: float = 0.15,
        save_models: bool = True,
    ) -> Dict[str, Dict]:
        """
        Train XGBoost models for both demand and wind.

        Returns a nested metrics dict:
            {
              'demand': {'XGBoost': {...}, 'Baseline': {...}},
              'wind':   {'XGBoost': {...}, 'Baseline': {...}},
            }
        """
        # ── demand ────────────────────────────────────────────────────────────
        print("\n[model] ─── Training Demand Model ─────────────────────────────")
        self.demand_model = XGBoostModel("demand")
        dm_metrics, dm_test = self.demand_model.train(df, demand_features, test_size)
        test_start = str(dm_test.index.min())

        bl_dm = self.baseline.evaluate(df, "demand", test_start)
        self.metrics["demand"] = {"XGBoost": dm_metrics, "Baseline": bl_dm}

        if save_models:
            self.demand_model.save()

        # ── wind ──────────────────────────────────────────────────────────────
        print("\n[model] ─── Training Wind Model ────────────────────────────────")
        self.wind_model = XGBoostModel("wind")
        wm_metrics, wm_test = self.wind_model.train(df, wind_features, test_size)
        test_start_w = str(wm_test.index.min())

        bl_wm = self.baseline.evaluate(df, "wind", test_start_w)
        self.metrics["wind"] = {"XGBoost": wm_metrics, "Baseline": bl_wm}

        if save_models:
            self.wind_model.save()

        # Save metrics to JSON
        metrics_path = MODEL_DIR / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)
        print(f"\n[model] Metrics saved → {metrics_path}")

        return self.metrics

    def predict_full(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run both models over the full dataset and append prediction columns.

        Adds columns:
            - demand_pred       (XGBoost)
            - wind_pred         (XGBoost)
            - demand_baseline   (24h lag)
            - wind_baseline     (24h lag)
        """
        out = df.copy()

        if self.demand_model and self.demand_model.is_trained:
            feats_d = [c for c in self.demand_model.features if c in out.columns]
            mask_d  = out[feats_d].notna().all(axis=1)
            out.loc[mask_d, "demand_pred"] = self.demand_model.predict(out[mask_d])
        else:
            out["demand_pred"] = np.nan

        if self.wind_model and self.wind_model.is_trained:
            feats_w = [c for c in self.wind_model.features if c in out.columns]
            mask_w  = out[feats_w].notna().all(axis=1)
            out.loc[mask_w, "wind_pred"] = self.wind_model.predict(out[mask_w])
        else:
            out["wind_pred"] = np.nan

        # Clip negative predictions (physical lower bound = 0)
        out["demand_pred"] = out["demand_pred"].clip(lower=0)
        out["wind_pred"]   = out["wind_pred"].clip(lower=0)

        # Baseline
        out["demand_baseline"] = self.baseline.predict(out, "demand").values
        out["wind_baseline"]   = self.baseline.predict(out, "wind").values

        print(
            f"[model] Predictions added → "
            f"demand coverage: {out['demand_pred'].notna().sum():,} rows | "
            f"wind coverage: {out['wind_pred'].notna().sum():,} rows"
        )
        return out

    def load_models(self) -> None:
        """Load pre-trained models from disk."""
        try:
            self.demand_model = XGBoostModel.load("demand")
        except FileNotFoundError:
            print("[model] No saved demand model found.")
        try:
            self.wind_model = XGBoostModel.load("wind")
        except FileNotFoundError:
            print("[model] No saved wind model found.")

    def metrics_df(self) -> pd.DataFrame:
        """Return metrics as a pretty DataFrame."""
        rows = []
        for target, model_metrics in self.metrics.items():
            for model_name, m in model_metrics.items():
                rows.append({"Target": target, "Model": model_name, **m})
        return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_pipeline import load_processed
    from src.features import build_features, get_feature_cols

    df_proc = load_processed()
    df_feat = build_features(df_proc)

    registry = ModelRegistry()
    metrics  = registry.train_all(
        df_feat,
        get_feature_cols("demand"),
        get_feature_cols("wind"),
    )

    print("\n── Metrics ──────────────────────────────────────────────────────────")
    print(registry.metrics_df().to_string(index=False))
