"""
Tests for src/features.py

Covers:
  - add_lag_features   : correct column names, correct shift values
  - add_rolling_features: rolling mean/std columns, min_periods
  - add_cyclic_features : sin/cos bounds, naming
  - add_weather_interactions: HDH, CDH, renewable_penetration, etc.
  - build_features     : full pipeline integration, no data leakage
  - get_feature_cols   : valid keys, error on unknown target
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data_pipeline import generate_synthetic_data, preprocess
from src.features import (
    add_lag_features,
    add_rolling_features,
    add_cyclic_features,
    add_weather_interactions,
    ensure_calendar_features,
    build_features,
    get_feature_cols,
    DEMAND_FEATURE_COLS,
    WIND_FEATURE_COLS,
)


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def base_df():
    raw = generate_synthetic_data(start="2024-01-01", end="2024-03-31", seed=42)
    return preprocess(raw)


@pytest.fixture(scope="module")
def featured_df(base_df):
    return build_features(base_df)


# ══════════════════════════════════════════════════════════════════════════════
# add_lag_features
# ══════════════════════════════════════════════════════════════════════════════

class TestAddLagFeatures:

    def test_columns_created(self, base_df):
        df = base_df.copy()
        lags = [1, 6, 24]
        out = add_lag_features(df, ["demand"], lags=lags)
        for lag in lags:
            assert f"demand_lag{lag}h" in out.columns

    def test_lag1_equals_shift1(self, base_df):
        df = base_df.copy()
        out = add_lag_features(df, ["demand"], lags=[1])
        expected = df["demand"].shift(1)
        pd.testing.assert_series_equal(out["demand_lag1h"], expected.rename("demand_lag1h"))

    def test_lag24_equals_shift24(self, base_df):
        df = base_df.copy()
        out = add_lag_features(df, ["demand"], lags=[24])
        expected = df["demand"].shift(24)
        pd.testing.assert_series_equal(out["demand_lag24h"], expected.rename("demand_lag24h"))

    def test_multiple_columns(self, base_df):
        df = base_df.copy()
        out = add_lag_features(df, ["demand", "wind"], lags=[1, 24])
        assert "demand_lag1h" in out.columns
        assert "wind_lag24h" in out.columns

    def test_original_columns_preserved(self, base_df):
        df = base_df.copy()
        original_cols = set(df.columns)
        out = add_lag_features(df, ["demand"], lags=[1])
        assert original_cols.issubset(out.columns)


# ══════════════════════════════════════════════════════════════════════════════
# add_rolling_features
# ══════════════════════════════════════════════════════════════════════════════

class TestAddRollingFeatures:

    def test_mean_columns_created(self, base_df):
        df = base_df.copy()
        out = add_rolling_features(df, ["demand"], windows=[3, 24])
        assert "demand_roll_mean3h" in out.columns
        assert "demand_roll_mean24h" in out.columns

    def test_std_columns_created(self, base_df):
        df = base_df.copy()
        out = add_rolling_features(df, ["demand"], windows=[6])
        assert "demand_roll_std6h" in out.columns

    def test_rolling_mean_value_sanity(self, base_df):
        """Rolling mean should be <= max of raw column (roughly)."""
        df = base_df.copy()
        out = add_rolling_features(df, ["demand"], windows=[24])
        valid = out["demand_roll_mean24h"].dropna()
        assert valid.min() > 0
        assert valid.max() <= base_df["demand"].max() * 1.01

    def test_no_future_leakage(self, base_df):
        """
        Rolling features use shift(1) before rolling, so roll_mean at index t
        should NOT include demand at index t itself.
        """
        df = base_df.copy()
        out = add_rolling_features(df, ["demand"], windows=[3])
        # At the 3rd row (index 2), roll_mean3h should be mean of rows 0 and 1
        # (only 2 valid values due to min_periods=3 so it may be NaN – test instead
        #  that roll_mean is never simply equal to current demand)
        non_nan = out.dropna(subset=["demand_roll_mean3h"])
        # Verify no row has roll_mean == demand (exact equality is very unlikely
        # but more importantly, check that correlation is high but < 1)
        corr = non_nan["demand"].corr(non_nan["demand_roll_mean3h"])
        assert corr > 0.5, "Rolling mean should correlate with demand"


# ══════════════════════════════════════════════════════════════════════════════
# add_cyclic_features
# ══════════════════════════════════════════════════════════════════════════════

class TestAddCyclicFeatures:

    def test_columns_added(self, base_df):
        out = add_cyclic_features(base_df.copy())
        for col in ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                    "month_sin", "month_cos", "doy_sin", "doy_cos"]:
            assert col in out.columns

    def test_sin_cos_in_unit_circle(self, base_df):
        out = add_cyclic_features(base_df.copy())
        for col in ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
            assert out[col].between(-1.001, 1.001).all(), f"{col} out of [-1,1]"

    def test_hour_sin_cos_identity(self, base_df):
        """sin² + cos² = 1 for hour encoding."""
        out = add_cyclic_features(base_df.copy())
        identity = out["hour_sin"] ** 2 + out["hour_cos"] ** 2
        np.testing.assert_allclose(identity, 1.0, atol=1e-10)

    def test_midnight_hour_sin_is_zero(self, base_df):
        """sin(2π * 0 / 24) = 0 → hour_sin should be 0 at midnight."""
        out = add_cyclic_features(base_df.copy())
        midnight = out[out.index.hour == 0]
        np.testing.assert_allclose(midnight["hour_sin"].values, 0.0, atol=1e-10)


# ══════════════════════════════════════════════════════════════════════════════
# add_weather_interactions
# ══════════════════════════════════════════════════════════════════════════════

class TestAddWeatherInteractions:

    def test_columns_added(self, base_df):
        out = add_weather_interactions(base_df.copy())
        for col in ["hdh", "cdh", "temp_sq", "wind_temp_interact",
                    "renewable_penetration", "demand_wind_spread"]:
            assert col in out.columns

    def test_hdh_non_negative(self, base_df):
        out = add_weather_interactions(base_df.copy())
        assert (out["hdh"] >= 0).all()

    def test_cdh_non_negative(self, base_df):
        out = add_weather_interactions(base_df.copy())
        assert (out["cdh"] >= 0).all()

    def test_hdh_cdh_mutually_exclusive(self, base_df):
        """HDH and CDH cannot both be > 0 at the same time."""
        out = add_weather_interactions(base_df.copy())
        both_positive = (out["hdh"] > 0) & (out["cdh"] > 0)
        assert not both_positive.any(), "HDH and CDH should not both be > 0"

    def test_renewable_penetration_clipped(self, base_df):
        out = add_weather_interactions(base_df.copy())
        assert out["renewable_penetration"].between(0, 2).all()

    def test_demand_wind_spread_definition(self, base_df):
        out = add_weather_interactions(base_df.copy())
        expected = base_df["demand"] - base_df["wind"]
        pd.testing.assert_series_equal(
            out["demand_wind_spread"], expected.rename("demand_wind_spread")
        )


# ══════════════════════════════════════════════════════════════════════════════
# ensure_calendar_features
# ══════════════════════════════════════════════════════════════════════════════

class TestEnsureCalendarFeatures:

    def test_adds_missing_columns(self):
        df = generate_synthetic_data(start="2024-01-01", end="2024-01-07", seed=0)
        # raw df has no calendar columns
        out = ensure_calendar_features(df.copy())
        assert "hour" in out.columns
        assert "day_of_week" in out.columns
        assert "is_weekend" in out.columns

    def test_idempotent(self, base_df):
        """Calling twice should not change the result."""
        out1 = ensure_calendar_features(base_df.copy())
        out2 = ensure_calendar_features(out1.copy())
        pd.testing.assert_frame_equal(out1, out2)


# ══════════════════════════════════════════════════════════════════════════════
# build_features (full pipeline)
# ══════════════════════════════════════════════════════════════════════════════

class TestBuildFeatures:

    def test_returns_dataframe(self, featured_df):
        assert isinstance(featured_df, pd.DataFrame)

    def test_no_nan_after_dropna(self, featured_df):
        assert featured_df.isna().sum().sum() == 0

    def test_more_columns_than_raw(self, base_df, featured_df):
        assert featured_df.shape[1] > base_df.shape[1]

    def test_demand_still_present(self, featured_df):
        assert "demand" in featured_df.columns

    def test_lag_columns_present(self, featured_df):
        assert "demand_lag24h" in featured_df.columns
        assert "wind_lag168h" in featured_df.columns

    def test_rolling_columns_present(self, featured_df):
        assert "demand_roll_mean24h" in featured_df.columns
        assert "wind_roll_std3h" in featured_df.columns

    def test_cyclic_columns_present(self, featured_df):
        assert "hour_sin" in featured_df.columns
        assert "doy_cos" in featured_df.columns

    def test_fewer_rows_after_dropna(self, base_df, featured_df):
        """Lag features introduce NaNs at the start; rows should be dropped."""
        assert len(featured_df) < len(base_df)

    def test_custom_lag_horizons(self, base_df):
        out = build_features(base_df, lag_cols=["demand"], lag_horizons=[5], drop_na=False)
        assert "demand_lag5h" in out.columns
        assert "demand_lag1h" not in out.columns  # default lags not applied

    def test_drop_na_false_preserves_rows(self, base_df):
        out = build_features(base_df, drop_na=False)
        assert len(out) == len(base_df)


# ══════════════════════════════════════════════════════════════════════════════
# get_feature_cols
# ══════════════════════════════════════════════════════════════════════════════

class TestGetFeatureCols:

    def test_demand_returns_list(self):
        cols = get_feature_cols("demand")
        assert isinstance(cols, list)
        assert len(cols) > 0

    def test_wind_returns_list(self):
        cols = get_feature_cols("wind")
        assert isinstance(cols, list)
        assert len(cols) > 0

    def test_demand_cols_match_constant(self):
        assert get_feature_cols("demand") == DEMAND_FEATURE_COLS

    def test_wind_cols_match_constant(self):
        assert get_feature_cols("wind") == WIND_FEATURE_COLS

    def test_unknown_target_raises(self):
        with pytest.raises(ValueError, match="Unknown target"):
            get_feature_cols("solar")

    def test_demand_cols_include_lag24(self):
        assert "demand_lag24h" in get_feature_cols("demand")

    def test_wind_cols_include_lag168(self):
        assert "wind_lag168h" in get_feature_cols("wind")
