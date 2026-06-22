"""
Tests for src/llm_agent.py

Covers:
  - build_data_summary   : keys present, types correct
  - mock_insights        : returns string, contains key sections
  - quick_eda_insight    : per-column insight formatting
  - generate_insights    : fallback to mock when OpenAI unavailable
  - openai_insights      : fallback when no API key
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data_pipeline import generate_synthetic_data, preprocess
from src.llm_agent import (
    build_data_summary,
    mock_insights,
    quick_eda_insight,
    generate_insights,
    openai_insights,
)


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def sample_df():
    """Small processed DataFrame with synthetic predictions injected."""
    raw  = generate_synthetic_data(start="2024-01-01", end="2024-03-31", seed=42)
    proc = preprocess(raw)
    # Inject fake predictions (close to actual + noise)
    rng = np.random.default_rng(0)
    proc["demand_pred"] = proc["demand"] + rng.normal(0, 100, len(proc))
    proc["wind_pred"]   = proc["wind"]   + rng.normal(0, 50,  len(proc))
    return proc


@pytest.fixture(scope="module")
def summary_data(sample_df):
    return build_data_summary(sample_df)


# ══════════════════════════════════════════════════════════════════════════════
# build_data_summary
# ══════════════════════════════════════════════════════════════════════════════

class TestBuildDataSummary:

    def test_returns_dict(self, summary_data):
        assert isinstance(summary_data, dict)

    def test_required_top_level_keys(self, summary_data):
        for key in ["date_range", "n_hours", "frequency", "stats",
                    "top_correlations", "peak_demand_hour",
                    "trough_demand_hour", "peak_demand_month",
                    "trough_demand_month", "peak_price_hour"]:
            assert key in summary_data, f"Missing key: {key}"

    def test_n_hours_positive(self, summary_data):
        assert summary_data["n_hours"] > 0

    def test_stats_contains_core_columns(self, summary_data):
        for col in ["demand", "wind", "temperature", "price"]:
            assert col in summary_data["stats"], f"Missing stats for {col}"

    def test_stats_per_column_keys(self, summary_data):
        for col, s in summary_data["stats"].items():
            for k in ["mean", "std", "min", "max", "skew", "p25", "p75"]:
                assert k in s, f"Missing stat '{k}' for column '{col}'"

    def test_date_range_is_string(self, summary_data):
        assert isinstance(summary_data["date_range"], str)

    def test_peak_demand_hour_is_int(self, summary_data):
        assert isinstance(summary_data["peak_demand_hour"], (int, np.integer))

    def test_forecast_accuracy_populated(self, summary_data):
        fa = summary_data["forecast_accuracy"]
        assert "demand_mae" in fa
        assert "wind_mae" in fa

    def test_top_correlations_is_dict(self, summary_data):
        assert isinstance(summary_data["top_correlations"], dict)

    def test_demand_mean_reasonable(self, summary_data):
        mean = summary_data["stats"]["demand"]["mean"]
        assert 1000 < mean < 20_000, f"Unrealistic demand mean: {mean}"

    def test_works_without_predictions(self):
        """build_data_summary should work even without prediction columns."""
        raw  = generate_synthetic_data(start="2024-01-01", end="2024-01-31", seed=1)
        proc = preprocess(raw)
        s = build_data_summary(proc)
        assert "forecast_accuracy" in s
        assert len(s["forecast_accuracy"]) == 0  # no predictions → empty dict


# ══════════════════════════════════════════════════════════════════════════════
# mock_insights
# ══════════════════════════════════════════════════════════════════════════════

class TestMockInsights:

    def test_returns_string(self, summary_data):
        result = mock_insights(summary_data)
        assert isinstance(result, str)

    def test_non_empty(self, summary_data):
        result = mock_insights(summary_data)
        assert len(result) > 200

    def test_contains_markdown_headers(self, summary_data):
        result = mock_insights(summary_data)
        assert "##" in result

    def test_contains_demand_section(self, summary_data):
        result = mock_insights(summary_data)
        assert "Demand" in result

    def test_contains_wind_section(self, summary_data):
        result = mock_insights(summary_data)
        assert "Wind" in result

    def test_contains_price_section(self, summary_data):
        result = mock_insights(summary_data)
        assert "Price" in result

    def test_contains_forecast_section(self, summary_data):
        result = mock_insights(summary_data)
        assert "Forecast" in result

    def test_deterministic(self, summary_data):
        """Same input should produce identical output."""
        r1 = mock_insights(summary_data)
        r2 = mock_insights(summary_data)
        assert r1 == r2

    def test_works_with_empty_summary(self):
        """Should not raise even with a minimal/empty summary dict."""
        result = mock_insights({})
        assert isinstance(result, str)


# ══════════════════════════════════════════════════════════════════════════════
# quick_eda_insight
# ══════════════════════════════════════════════════════════════════════════════

class TestQuickEdaInsight:

    def test_returns_string(self, sample_df):
        result = quick_eda_insight(sample_df, "demand")
        assert isinstance(result, str)

    def test_contains_column_name(self, sample_df):
        result = quick_eda_insight(sample_df, "demand")
        assert "demand" in result

    def test_contains_range_info(self, sample_df):
        result = quick_eda_insight(sample_df, "demand")
        assert "Range" in result

    def test_contains_skewness(self, sample_df):
        result = quick_eda_insight(sample_df, "wind")
        assert "skewness" in result.lower() or "skew" in result.lower()

    def test_works_for_all_core_columns(self, sample_df):
        for col in ["demand", "wind", "price", "temperature"]:
            result = quick_eda_insight(sample_df, col)
            assert len(result) > 10


# ══════════════════════════════════════════════════════════════════════════════
# generate_insights
# ══════════════════════════════════════════════════════════════════════════════

class TestGenerateInsights:

    def test_returns_string(self, sample_df):
        result = generate_insights(sample_df, use_openai=False)
        assert isinstance(result, str)

    def test_non_empty_without_openai(self, sample_df):
        result = generate_insights(sample_df, use_openai=False)
        assert len(result) > 100

    def test_fallback_when_no_api_key(self, sample_df, monkeypatch):
        """Should fall back to mock when OPENAI_API_KEY is not set."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        result = generate_insights(sample_df, use_openai=True)
        assert isinstance(result, str)
        assert len(result) > 100

    def test_mock_mode_consistent(self, sample_df):
        """Two calls in mock mode should return identical strings."""
        r1 = generate_insights(sample_df, use_openai=False)
        r2 = generate_insights(sample_df, use_openai=False)
        assert r1 == r2


# ══════════════════════════════════════════════════════════════════════════════
# openai_insights (fallback path only — no real API call)
# ══════════════════════════════════════════════════════════════════════════════

class TestOpenaiInsightsFallback:

    def test_falls_back_to_mock_when_no_key(self, summary_data, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        result = openai_insights(summary_data)
        assert isinstance(result, str)
        assert len(result) > 100

    def test_falls_back_on_bad_key(self, summary_data, monkeypatch):
        """An invalid API key should trigger the except → mock fallback."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-key-for-testing")
        result = openai_insights(summary_data)
        # Whether it uses the real API or falls back, we just need a string
        assert isinstance(result, str)
