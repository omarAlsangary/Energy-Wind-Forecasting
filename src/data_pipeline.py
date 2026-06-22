"""
Data Pipeline: Load, generate synthetic data, and preprocess
for Energy Demand & Wind Forecasting project.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# Synthetic Data Generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_synthetic_data(
    start: str = "2023-01-01",
    end: str = "2024-12-31",
    freq: str = "h",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic synthetic hourly energy market data.

    Features generated:
        - demand        : MW electricity demand
        - wind          : MW wind generation
        - temperature   : °C ambient temperature
        - price         : €/MWh spot price
        - solar         : MW solar generation (bonus feature)
    """
    np.random.seed(seed)
    idx = pd.date_range(start=start, end=end, freq=freq)
    n = len(idx)

    # ── time components ──────────────────────────────────────────────────────
    hour      = np.array(idx.hour,      dtype=float)   # 0-23
    dayofyear = np.array(idx.dayofyear, dtype=float)   # 1-366
    weekday   = np.array(idx.dayofweek, dtype=float)   # 0=Mon … 6=Sun

    # ── temperature (seasonal + diurnal + noise) ─────────────────────────────
    temp_seasonal = 12 * np.sin(2 * np.pi * (dayofyear - 80) / 365)   # annual cycle
    temp_diurnal  =  4 * np.sin(2 * np.pi * (hour - 14)     / 24)     # daily peak at 14h
    temp_noise    = np.random.normal(0, 1.5, n)
    temperature   = 10 + temp_seasonal + temp_diurnal + temp_noise     # mean ≈ 10°C

    # ── electricity demand ────────────────────────────────────────────────────
    # High in winter/summer (heating/cooling), low in spring/autumn
    demand_seasonal  = 2500 * (1 - 0.3 * np.abs(np.sin(np.pi * dayofyear / 365)))
    # Morning ramp (8h), evening peak (19h), low at night
    demand_diurnal   = (
        1200 * np.exp(-0.5 * ((hour - 8)  / 3) ** 2)  # morning peak
      + 1500 * np.exp(-0.5 * ((hour - 19) / 2) ** 2)  # evening peak
      -  600 * np.exp(-0.5 * ((hour - 3)  / 2) ** 2)  # overnight valley
    )
    # Weekday / weekend effect
    weekend_mask   = (weekday >= 5).astype(float)
    demand_weekend = -800 * weekend_mask
    # Temperature sensitivity: cold/hot → higher demand
    demand_temp    = 30 * np.abs(temperature - 15)
    demand_trend   = np.linspace(0, 500, n)          # slight upward trend
    demand_noise   = np.random.normal(0, 200, n)
    demand = (
        6000
        + demand_seasonal
        + demand_diurnal
        + demand_weekend
        + demand_temp
        + demand_trend
        + demand_noise
    ).clip(min=1000)

    # ── wind generation ───────────────────────────────────────────────────────
    # Higher in winter, overnight, negatively correlated with demand peaks
    wind_seasonal = 800 * (1 + 0.6 * np.cos(2 * np.pi * (dayofyear - 15) / 365))
    wind_diurnal  = -300 * np.sin(2 * np.pi * (hour - 6) / 24)  # calmer midday
    wind_noise    = np.random.exponential(300, n)                # right-skewed bursts
    wind = (wind_seasonal + wind_diurnal + wind_noise).clip(min=0, max=4000)

    # ── solar generation ──────────────────────────────────────────────────────
    # Only during daylight hours, peaks in summer
    solar_daily    = np.maximum(0, np.sin(np.pi * (hour - 6) / 12))   # 6h-18h
    solar_seasonal = 1 + 0.8 * np.sin(2 * np.pi * (dayofyear - 80) / 365)
    solar_noise    = np.random.normal(1, 0.2, n).clip(0.1)
    solar = (solar_daily * solar_seasonal * solar_noise * 600).clip(min=0)

    # ── spot price ────────────────────────────────────────────────────────────
    # Merit-order: price rises with demand, falls with renewables
    renewable_surplus = (wind + solar) / demand
    price = (
        40                               # base price
        + 0.008 * demand                 # demand push
        - 15    * renewable_surplus      # renewable suppression
        + np.random.normal(0, 4, n)     # market noise
    ).clip(min=5)

    df = pd.DataFrame(
        {
            "demand":      demand.round(1),
            "wind":        wind.round(1),
            "solar":       solar.round(1),
            "temperature": temperature.round(2),
            "price":       price.round(2),
        },
        index=idx,
    )
    df.index.name = "timestamp"
    return df


# ──────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────────────────────────────────────

def save_raw(df: pd.DataFrame, filename: str = "energy_data_raw.csv") -> Path:
    """Persist raw dataset to disk."""
    path = RAW_DIR / filename
    df.to_csv(path)
    print(f"[data_pipeline] Raw data saved → {path}  ({len(df):,} rows)")
    return path


def load_raw(filename: str = "energy_data_raw.csv") -> pd.DataFrame:
    """Load raw dataset from disk (generates it if not present)."""
    path = RAW_DIR / filename
    if not path.exists():
        print("[data_pipeline] Raw file not found – generating synthetic data …")
        df = generate_synthetic_data()
        save_raw(df, filename)
    else:
        df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
        print(f"[data_pipeline] Loaded raw data from {path}  ({len(df):,} rows)")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and enrich raw DataFrame:
      - Remove duplicate indices
      - Fill short gaps (< 3 h) via forward-fill
      - Add calendar columns
      - Winsorise extreme outliers (> 3 σ) at the 1 % / 99 % percentiles
    """
    # ── de-duplicate ─────────────────────────────────────────────────────────
    df = df[~df.index.duplicated(keep="first")]

    # ── fill gaps ─────────────────────────────────────────────────────────────
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_idx)
    df = df.ffill(limit=3).dropna()
    df.index.name = "timestamp"

    # ── calendar features ─────────────────────────────────────────────────────
    df["hour"]       = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"]      = df.index.month
    df["quarter"]    = df.index.quarter
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    df["is_peak_hour"] = df["hour"].between(7, 22).astype(int)

    # ── winsorise numeric columns ─────────────────────────────────────────────
    num_cols = ["demand", "wind", "solar", "temperature", "price"]
    for col in num_cols:
        lo = df[col].quantile(0.01)
        hi = df[col].quantile(0.99)
        df[col] = df[col].clip(lower=lo, upper=hi)

    print(f"[data_pipeline] Preprocessed → {len(df):,} rows, {df.shape[1]} columns")
    return df


def save_processed(df: pd.DataFrame, filename: str = "energy_data_processed.csv") -> Path:
    """Persist processed dataset to disk."""
    path = PROCESSED_DIR / filename
    df.to_csv(path)
    print(f"[data_pipeline] Processed data saved → {path}")
    return path


def load_processed(filename: str = "energy_data_processed.csv") -> pd.DataFrame:
    """Load (or regenerate) the processed dataset."""
    path = PROCESSED_DIR / filename
    if not path.exists():
        print("[data_pipeline] Processed file not found – running pipeline …")
        df_raw = load_raw()
        df     = preprocess(df_raw)
        save_processed(df, filename)
    else:
        df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
        print(f"[data_pipeline] Loaded processed data  ({len(df):,} rows, {df.shape[1]} cols)")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Public entry-point
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline(force_regenerate: bool = False) -> pd.DataFrame:
    """
    Convenience wrapper: generate → preprocess → save.

    Parameters
    ----------
    force_regenerate : bool
        If True, regenerate synthetic data even if cached files exist.
    """
    if force_regenerate:
        df_raw = generate_synthetic_data()
        save_raw(df_raw)
        df = preprocess(df_raw)
        save_processed(df)
    else:
        df = load_processed()
    return df


if __name__ == "__main__":
    df = run_pipeline(force_regenerate=True)
    print(df.head())
    print(df.describe().T.round(2))
