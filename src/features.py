"""
Feature Engineering for Energy Demand & Wind Forecasting.

Creates time-series features including:
  - Calendar features (hour, weekday, month, …)
  - Lag features (1 h, 24 h, 168 h)
  - Rolling statistics (3 h, 24 h mean & std)
  - Weather interaction terms
  - Fourier (cyclic) encodings for periodicity
"""

import numpy as np
import pandas as pd
from typing import List, Optional
import warnings
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# Lag features
# ──────────────────────────────────────────────────────────────────────────────

def add_lag_features(
    df: pd.DataFrame,
    columns: List[str],
    lags: List[int] = [1, 2, 3, 6, 12, 24, 48, 168],
) -> pd.DataFrame:
    """
    Add lagged versions of the specified columns.

    Parameters
    ----------
    df      : DataFrame with DatetimeIndex (hourly)
    columns : columns to lag
    lags    : lag horizons in hours
    """
    for col in columns:
        for lag in lags:
            df[f"{col}_lag{lag}h"] = df[col].shift(lag)
    print(f"[features] Lag features added for {columns} at lags={lags}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Rolling statistics
# ──────────────────────────────────────────────────────────────────────────────

def add_rolling_features(
    df: pd.DataFrame,
    columns: List[str],
    windows: List[int] = [3, 6, 24, 48],
) -> pd.DataFrame:
    """
    Add rolling mean and standard deviation for the specified columns.
    Uses a minimum of `window` observations (so first rows will be NaN).
    """
    for col in columns:
        for w in windows:
            df[f"{col}_roll_mean{w}h"] = (
                df[col].shift(1).rolling(window=w, min_periods=w).mean()
            )
            df[f"{col}_roll_std{w}h"] = (
                df[col].shift(1).rolling(window=w, min_periods=w).std()
            )
    print(f"[features] Rolling features added for {columns} with windows={windows}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Fourier / cyclic encodings
# ──────────────────────────────────────────────────────────────────────────────

def add_cyclic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode cyclic time variables using sin/cos so that boundary effects are
    handled correctly (e.g. hour 23 ≈ hour 0).
    """
    # Hour of day  (period = 24)
    df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)

    # Day of week  (period = 7)
    df["dow_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)

    # Month of year (period = 12)
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)

    # Day of year  (period = 365)
    df["doy_sin"] = np.sin(2 * np.pi * df.index.dayofyear / 365)
    df["doy_cos"] = np.cos(2 * np.pi * df.index.dayofyear / 365)

    print("[features] Cyclic (sin/cos) encodings added")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Weather interaction features
# ──────────────────────────────────────────────────────────────────────────────

def add_weather_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive domain-specific interaction terms that capture physical relationships
    between temperature, demand, and renewable generation.
    """
    # Heating Degree Hours (HDD) and Cooling Degree Hours (CDH)
    base_temp = 15.0
    df["hdh"] = np.maximum(base_temp - df["temperature"], 0)   # heating demand proxy
    df["cdh"] = np.maximum(df["temperature"] - base_temp, 0)   # cooling demand proxy

    # Temperature squared (non-linear comfort zone effect)
    df["temp_sq"] = df["temperature"] ** 2

    # Wind × temperature interaction (cold windy days → even higher demand)
    df["wind_temp_interact"] = df["wind"] * df["temperature"].abs()

    # Renewable penetration (fraction of demand met by renewables)
    renewable = df["wind"] + df.get("solar", pd.Series(0, index=df.index))
    df["renewable_penetration"] = (renewable / df["demand"]).clip(0, 2)

    # Demand–wind spread (positive → demand dominates → bullish price signal)
    df["demand_wind_spread"] = df["demand"] - df["wind"]

    print("[features] Weather interaction features added")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Calendar / binary features
# ──────────────────────────────────────────────────────────────────────────────

def ensure_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure calendar columns are present (idempotent — safe to call again).
    """
    if "hour" not in df.columns:
        df["hour"]       = df.index.hour
    if "day_of_week" not in df.columns:
        df["day_of_week"] = df.index.dayofweek
    if "month" not in df.columns:
        df["month"]      = df.index.month
    if "quarter" not in df.columns:
        df["quarter"]    = df.index.quarter
    if "is_weekend" not in df.columns:
        df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    if "is_peak_hour" not in df.columns:
        df["is_peak_hour"] = df["hour"].between(7, 22).astype(int)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Master feature builder
# ──────────────────────────────────────────────────────────────────────────────

def build_features(
    df: pd.DataFrame,
    lag_cols: Optional[List[str]] = None,
    rolling_cols: Optional[List[str]] = None,
    lag_horizons: Optional[List[int]] = None,
    rolling_windows: Optional[List[int]] = None,
    drop_na: bool = True,
) -> pd.DataFrame:
    """
    Full feature-engineering pipeline.

    Parameters
    ----------
    df              : preprocessed DataFrame (output of data_pipeline.preprocess)
    lag_cols        : columns to create lag features for
    rolling_cols    : columns to create rolling stats for
    lag_horizons    : list of lag steps (hours); default [1,2,3,6,12,24,48,168]
    rolling_windows : list of rolling windows (hours); default [3,6,24,48]
    drop_na         : whether to drop rows with NaN (from lags/rolling)

    Returns
    -------
    DataFrame with all engineered features appended.
    """
    df = df.copy()

    if lag_cols is None:
        lag_cols = ["demand", "wind", "temperature", "price"]
    if rolling_cols is None:
        rolling_cols = ["demand", "wind", "temperature", "price"]
    if lag_horizons is None:
        lag_horizons = [1, 2, 3, 6, 12, 24, 48, 168]
    if rolling_windows is None:
        rolling_windows = [3, 6, 24, 48]

    df = ensure_calendar_features(df)
    df = add_cyclic_features(df)
    df = add_lag_features(df, lag_cols, lags=lag_horizons)
    df = add_rolling_features(df, rolling_cols, windows=rolling_windows)
    df = add_weather_interactions(df)

    if drop_na:
        before = len(df)
        df = df.dropna()
        dropped = before - len(df)
        print(f"[features] Dropped {dropped:,} NaN rows → {len(df):,} usable rows remain")

    print(f"[features] Final feature matrix: {df.shape[1]} columns, {len(df):,} rows")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Feature selector helper
# ──────────────────────────────────────────────────────────────────────────────

DEMAND_FEATURE_COLS = [
    # calendar / cyclic
    "hour", "day_of_week", "month", "quarter", "is_weekend", "is_peak_hour",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "doy_sin", "doy_cos",
    # demand history
    "demand_lag1h", "demand_lag2h", "demand_lag3h", "demand_lag6h",
    "demand_lag12h", "demand_lag24h", "demand_lag48h", "demand_lag168h",
    "demand_roll_mean3h", "demand_roll_mean24h",
    "demand_roll_std3h",  "demand_roll_std24h",
    # weather
    "temperature", "temperature_lag1h", "temperature_lag24h",
    "hdh", "cdh", "temp_sq",
    # price / wind context
    "wind_lag24h", "wind_lag168h",
    "price_lag24h",
    # interactions
    "demand_wind_spread", "renewable_penetration",
]

WIND_FEATURE_COLS = [
    # calendar / cyclic
    "hour", "day_of_week", "month", "quarter", "is_weekend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "doy_sin", "doy_cos",
    # wind history
    "wind_lag1h", "wind_lag2h", "wind_lag3h", "wind_lag6h",
    "wind_lag12h", "wind_lag24h", "wind_lag48h", "wind_lag168h",
    "wind_roll_mean3h", "wind_roll_mean24h",
    "wind_roll_std3h",  "wind_roll_std24h",
    # weather
    "temperature", "temperature_lag1h",
    "wind_temp_interact",
    # demand context
    "demand_lag24h",
]


def get_feature_cols(target: str) -> List[str]:
    """
    Return the list of feature columns for a given target variable.

    Parameters
    ----------
    target : 'demand' or 'wind'
    """
    mapping = {
        "demand": DEMAND_FEATURE_COLS,
        "wind":   WIND_FEATURE_COLS,
    }
    if target not in mapping:
        raise ValueError(f"Unknown target '{target}'. Choose from {list(mapping)}")
    return mapping[target]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_pipeline import load_processed

    df_proc = load_processed()
    df_feat = build_features(df_proc)
    print(df_feat[get_feature_cols("demand")].describe().T)
