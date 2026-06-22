"""
Tests for src/data_pipeline.py

Covers:
  - Synthetic data generation (shape, dtypes, value ranges)
  - Preprocessing (de-duplication, gap-fill, calendar columns, winsorisation)
  - save / load round-trip
  - run_pipeline convenience wrapper
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import tempfile
import shutil

# ── make sure the project root is on the path ────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data_pipeline import (
    generate_synthetic_data,
    preprocess,
    save_raw,
    load_raw,
    save_processed,
    load_processed,
    run_pipeline,
    RAW_DIR,
    PROCESSED_DIR,
)


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def raw_df():
    """Generate a small synthetic dataset for the test session."""
    return generate_synthetic_data(start="2024-01-01", end="2024-01-31", seed=0)


@pytest.fixture(scope="module")
def processed_df(raw_df):
    return preprocess(raw_df)


# ══════════════════════════════════════════════════════════════════════════════
# generate_synthetic_data
# ══════════════════════════════════════════════════════════════════════════════

class TestGenerateSyntheticData:

    def test_returns_dataframe(self, raw_df):
        assert isinstance(raw_df, pd.DataFrame)

    def test_index_is_datetime(self, raw_df):
        assert isinstance(raw_df.index, pd.DatetimeIndex)

    def test_index_name(self, raw_df):
        assert raw_df.index.name == "timestamp"

    def test_required_columns_present(self, raw_df):
        required = {"demand", "wind", "solar", "temperature", "price"}
        assert required.issubset(raw_df.columns)

    def test_demand_positive(self, raw_df):
        assert (raw_df["demand"] > 0).all(), "All demand values must be positive"

    def test_wind_non_negative(self, raw_df):
        assert (raw_df["wind"] >= 0).all()

    def test_solar_non_negative(self, raw_df):
        assert (raw_df["solar"] >= 0).all()

    def test_price_positive(self, raw_df):
        assert (raw_df["price"] > 0).all()

    def test_row_count_matches_date_range(self):
        df = generate_synthetic_data(start="2024-01-01", end="2024-01-07", freq="h")
        # pd.date_range("2024-01-01", "2024-01-07", freq="h") is inclusive on both ends
        # = 6 full days = 144 hours + 1 (midnight Jan-01) + 1 (midnight Jan-07) = 145 rows
        expected = len(pd.date_range("2024-01-01", "2024-01-07", freq="h"))
        assert len(df) == expected

    def test_reproducibility(self):
        df1 = generate_synthetic_data(start="2024-01-01", end="2024-01-03", seed=99)
        df2 = generate_synthetic_data(start="2024-01-01", end="2024-01-03", seed=99)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self):
        df1 = generate_synthetic_data(start="2024-01-01", end="2024-01-03", seed=1)
        df2 = generate_synthetic_data(start="2024-01-01", end="2024-01-03", seed=2)
        assert not df1["demand"].equals(df2["demand"])

    def test_demand_reasonable_range(self, raw_df):
        # Realistic demand should be between 1000 MW and ~15000 MW
        assert raw_df["demand"].min() >= 1000
        assert raw_df["demand"].max() < 20_000

    def test_no_nan_in_output(self, raw_df):
        assert raw_df.isna().sum().sum() == 0


# ══════════════════════════════════════════════════════════════════════════════
# preprocess
# ══════════════════════════════════════════════════════════════════════════════

class TestPreprocess:

    def test_returns_dataframe(self, processed_df):
        assert isinstance(processed_df, pd.DataFrame)

    def test_calendar_columns_added(self, processed_df):
        for col in ["hour", "day_of_week", "month", "quarter", "is_weekend", "is_peak_hour"]:
            assert col in processed_df.columns, f"Missing calendar column: {col}"

    def test_hour_range(self, processed_df):
        assert processed_df["hour"].between(0, 23).all()

    def test_day_of_week_range(self, processed_df):
        assert processed_df["day_of_week"].between(0, 6).all()

    def test_month_range(self, processed_df):
        assert processed_df["month"].between(1, 12).all()

    def test_is_weekend_binary(self, processed_df):
        assert set(processed_df["is_weekend"].unique()).issubset({0, 1})

    def test_is_peak_hour_binary(self, processed_df):
        assert set(processed_df["is_peak_hour"].unique()).issubset({0, 1})

    def test_no_duplicate_index(self, processed_df):
        assert not processed_df.index.duplicated().any()

    def test_no_nan_after_preprocess(self, processed_df):
        assert processed_df.isna().sum().sum() == 0

    def test_winsorisation_clips_outliers(self):
        """Manually inject an extreme value and verify it gets clipped."""
        df = generate_synthetic_data(start="2024-01-01", end="2024-01-31", seed=7)
        df.loc[df.index[10], "demand"] = 999_999  # extreme outlier
        out = preprocess(df)
        assert out["demand"].max() < 999_999, "Winsorisation should clip extreme outliers"

    def test_gap_filling(self):
        """Remove a few rows and verify they are forward-filled."""
        df = generate_synthetic_data(start="2024-01-01", end="2024-01-07", seed=3)
        # drop 2 consecutive hours
        drop_idx = df.index[24:26]
        df_gapped = df.drop(drop_idx)
        out = preprocess(df_gapped)
        # After reindex + ffill, those timestamps should be present again
        for ts in drop_idx:
            assert ts in out.index

    def test_deduplication(self):
        df = generate_synthetic_data(start="2024-01-01", end="2024-01-07", seed=4)
        # duplicate first row
        dup = pd.concat([df.iloc[[0]], df])
        out = preprocess(dup)
        assert not out.index.duplicated().any()


# ══════════════════════════════════════════════════════════════════════════════
# I/O helpers (save / load)
# ══════════════════════════════════════════════════════════════════════════════

class TestIOHelpers:

    def test_save_and_load_raw_roundtrip(self, raw_df, tmp_path, monkeypatch):
        # Redirect RAW_DIR to a temp directory
        monkeypatch.setattr("src.data_pipeline.RAW_DIR", tmp_path)
        save_raw(raw_df, "test_raw.csv")
        loaded = load_raw("test_raw.csv")
        # Check shape and key columns
        assert loaded.shape[0] == raw_df.shape[0]
        assert "demand" in loaded.columns

    def test_save_and_load_processed_roundtrip(self, processed_df, tmp_path, monkeypatch):
        monkeypatch.setattr("src.data_pipeline.PROCESSED_DIR", tmp_path)
        save_processed(processed_df, "test_proc.csv")
        loaded = load_processed("test_proc.csv")
        assert loaded.shape[0] == processed_df.shape[0]


# ══════════════════════════════════════════════════════════════════════════════
# run_pipeline
# ══════════════════════════════════════════════════════════════════════════════

class TestRunPipeline:

    def test_returns_dataframe(self):
        """run_pipeline(force=True) should return a processed DataFrame."""
        # Use force=False to use cached data (faster test)
        df = run_pipeline(force_regenerate=False)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_output_has_calendar_columns(self):
        df = run_pipeline(force_regenerate=False)
        assert "hour" in df.columns

    def test_no_nan(self):
        df = run_pipeline(force_regenerate=False)
        assert df.isna().sum().sum() == 0
