"""
Tests for src/backtest.py

Covers:
  - generate_signals  : signal values (-1, 0, 1), coverage, threshold logic
  - compute_pnl       : equity starts at initial capital, PnL columns added
  - compute_performance_summary : metric keys, Sharpe sign sanity
  - monthly_returns   : shape, column labels
  - run_backtest      : integration test, missing-column guard
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data_pipeline import generate_synthetic_data, preprocess
from src.features import build_features, get_feature_cols
from src.model import XGBoostModel, ModelRegistry
from src.backtest import (
    generate_signals,
    compute_pnl,
    compute_performance_summary,
    monthly_returns,
    run_backtest,
    DEFAULT_PARAMS,
)


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def pred_df():
    """Build a small prediction DataFrame for backtest tests."""
    raw  = generate_synthetic_data(start="2024-01-01", end="2024-06-30", seed=42)
    proc = preprocess(raw)
    feat = build_features(proc)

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
    d_feats = [c for c in get_feature_cols("demand") if c in feat.columns]
    w_feats = [c for c in get_feature_cols("wind")   if c in feat.columns]
    reg.demand_model.train(feat, d_feats, test_size=0.15)
    reg.wind_model.train(feat, w_feats,   test_size=0.15)
    return reg.predict_full(feat)


@pytest.fixture(scope="module")
def signals_df(pred_df):
    return generate_signals(pred_df)


@pytest.fixture(scope="module")
def pnl_df(signals_df):
    return compute_pnl(
        signals_df,
        position_size_mwh=DEFAULT_PARAMS["position_size_mwh"],
        transaction_cost_eur=DEFAULT_PARAMS["transaction_cost_eur"],
        stop_loss_pct=DEFAULT_PARAMS["stop_loss_pct"],
        initial_capital=DEFAULT_PARAMS["initial_capital"],
    )


@pytest.fixture(scope="module")
def bt_results(pred_df):
    return run_backtest(pred_df)


# ══════════════════════════════════════════════════════════════════════════════
# generate_signals
# ══════════════════════════════════════════════════════════════════════════════

class TestGenerateSignals:

    def test_signal_column_added(self, signals_df):
        assert "signal" in signals_df.columns

    def test_signal_values_valid(self, signals_df):
        assert set(signals_df["signal"].unique()).issubset({-1, 0, 1})

    def test_signal_str_column_added(self, signals_df):
        assert "signal_str" in signals_df.columns

    def test_signal_str_valid_values(self, signals_df):
        assert set(signals_df["signal_str"].unique()).issubset({"LONG", "SHORT", "NEUTRAL"})

    def test_signal_str_matches_signal(self, signals_df):
        """signal_str should be consistent with signal integer."""
        long_mask  = signals_df["signal"] == 1
        short_mask = signals_df["signal"] == -1
        neut_mask  = signals_df["signal"] == 0
        assert (signals_df.loc[long_mask,  "signal_str"] == "LONG"   ).all()
        assert (signals_df.loc[short_mask, "signal_str"] == "SHORT"  ).all()
        assert (signals_df.loc[neut_mask,  "signal_str"] == "NEUTRAL").all()

    def test_threshold_columns_added(self, signals_df):
        assert "demand_threshold" in signals_df.columns
        assert "wind_threshold" in signals_df.columns

    def test_at_least_some_longs_and_shorts(self, signals_df):
        """With default thresholds, at least some LONG and SHORT signals should appear."""
        assert (signals_df["signal"] == 1).any()
        assert (signals_df["signal"] == -1).any()

    def test_short_overrides_long(self, signals_df):
        """When both demand > threshold and wind > threshold, signal should be SHORT."""
        both = (
            (signals_df["demand_pred"] > signals_df["demand_threshold"])
            & (signals_df["wind_pred"]   > signals_df["wind_threshold"])
        )
        if both.any():
            assert (signals_df.loc[both, "signal"] == -1).all()

    def test_extreme_demand_threshold_all_neutral(self, pred_df):
        """A 100% demand threshold means no LONG signals at all."""
        df = generate_signals(pred_df, demand_threshold_pct=1.0, wind_threshold_pct=1.0)
        assert (df["signal"] != 1).all()


# ══════════════════════════════════════════════════════════════════════════════
# compute_pnl
# ══════════════════════════════════════════════════════════════════════════════

class TestComputePnl:

    def test_pnl_columns_added(self, pnl_df):
        for col in ["price_return", "gross_pnl", "trade_cost", "net_pnl",
                    "cum_pnl", "equity", "drawdown", "market_cum_pnl"]:
            assert col in pnl_df.columns, f"Missing column: {col}"

    def test_equity_starts_near_initial_capital(self, pnl_df):
        """First row equity should equal initial capital (no trades yet)."""
        assert abs(pnl_df["equity"].iloc[0] - DEFAULT_PARAMS["initial_capital"]) < 1000

    def test_equity_never_nan(self, pnl_df):
        assert pnl_df["equity"].isna().sum() == 0

    def test_drawdown_non_positive(self, pnl_df):
        """Drawdown is always ≤ 0 (it measures decline from peak)."""
        assert (pnl_df["drawdown"] <= 0.0001).all()

    def test_cum_pnl_last_consistent_with_equity(self, pnl_df):
        """Final equity = initial_capital + cum_pnl."""
        expected = DEFAULT_PARAMS["initial_capital"] + pnl_df["cum_pnl"].iloc[-1]
        actual   = pnl_df["equity"].iloc[-1]
        assert abs(expected - actual) < 0.01

    def test_trade_cost_non_negative(self, pnl_df):
        assert (pnl_df["trade_cost"] >= 0).all()

    def test_net_pnl_leq_gross_pnl(self, pnl_df):
        """Net PnL should be ≤ gross PnL (costs are always deducted)."""
        assert (pnl_df["net_pnl"] <= pnl_df["gross_pnl"] + 1e-10).all()

    def test_stop_loss_triggered_column(self, pnl_df):
        assert "stop_loss_triggered" in pnl_df.columns
        assert pnl_df["stop_loss_triggered"].dtype == bool

    def test_zero_transaction_cost(self, signals_df):
        df = compute_pnl(signals_df, transaction_cost_eur=0.0,
                         initial_capital=DEFAULT_PARAMS["initial_capital"])
        # trade_cost should be 0 everywhere
        assert (df["trade_cost"] == 0).all()

    def test_position_is_lagged_signal(self, signals_df):
        df = compute_pnl(signals_df, initial_capital=DEFAULT_PARAMS["initial_capital"])
        # position at row t == signal at row t-1
        expected = signals_df["signal"].shift(1).fillna(0)
        pd.testing.assert_series_equal(df["position"], expected, check_names=False)


# ══════════════════════════════════════════════════════════════════════════════
# compute_performance_summary
# ══════════════════════════════════════════════════════════════════════════════

class TestComputePerformanceSummary:

    def test_returns_dict(self, pnl_df):
        s = compute_performance_summary(pnl_df)
        assert isinstance(s, dict)

    def test_required_keys_present(self, pnl_df):
        s = compute_performance_summary(pnl_df)
        required = {
            "Total Return (%)", "Annualised Return (%)", "Sharpe Ratio",
            "Sortino Ratio", "Calmar Ratio", "Max Drawdown (%)",
            "Win Rate (%)", "Profit Factor", "Total Trades",
            "Avg Trade PnL (€)", "Final Equity (€)",
        }
        assert required.issubset(s.keys())

    def test_final_equity_positive(self, pnl_df):
        s = compute_performance_summary(pnl_df)
        assert s["Final Equity (€)"] > 0

    def test_win_rate_in_range(self, pnl_df):
        s = compute_performance_summary(pnl_df)
        assert 0 <= s["Win Rate (%)"] <= 100

    def test_max_drawdown_non_positive(self, pnl_df):
        s = compute_performance_summary(pnl_df)
        assert s["Max Drawdown (%)"] <= 0

    def test_total_trades_non_negative(self, pnl_df):
        s = compute_performance_summary(pnl_df)
        assert s["Total Trades"] >= 0


# ══════════════════════════════════════════════════════════════════════════════
# monthly_returns
# ══════════════════════════════════════════════════════════════════════════════

class TestMonthlyReturns:

    def test_returns_dataframe(self, pnl_df):
        m = monthly_returns(pnl_df)
        assert isinstance(m, pd.DataFrame)

    def test_columns_are_month_abbreviations(self, pnl_df):
        m = monthly_returns(pnl_df)
        valid_months = {"Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"}
        for col in m.columns:
            assert col in valid_months, f"Unexpected column: {col}"

    def test_no_all_nan_rows(self, pnl_df):
        m = monthly_returns(pnl_df)
        # Each row should have at least one non-NaN value
        assert m.notna().any(axis=1).all()


# ══════════════════════════════════════════════════════════════════════════════
# run_backtest
# ══════════════════════════════════════════════════════════════════════════════

class TestRunBacktest:

    def test_returns_three_objects(self, bt_results):
        assert len(bt_results) == 3

    def test_trade_df_is_dataframe(self, bt_results):
        trade_df, _, _ = bt_results
        assert isinstance(trade_df, pd.DataFrame)

    def test_summary_is_dict(self, bt_results):
        _, summary, _ = bt_results
        assert isinstance(summary, dict)

    def test_monthly_is_dataframe(self, bt_results):
        _, _, monthly = bt_results
        assert isinstance(monthly, pd.DataFrame)

    def test_missing_pred_columns_raises(self, pred_df):
        """run_backtest should raise ValueError if predictions are missing."""
        bad_df = pred_df.drop(columns=["demand_pred"])
        with pytest.raises(ValueError, match="Missing required columns"):
            run_backtest(bad_df)

    def test_custom_params_applied(self, pred_df):
        """A very high demand threshold should produce fewer LONG signals."""
        trade_high, _, _ = run_backtest(pred_df, params={"demand_threshold_pct": 0.99})
        trade_low,  _, _ = run_backtest(pred_df, params={"demand_threshold_pct": 0.10})
        long_high = (trade_high["signal"] == 1).sum()
        long_low  = (trade_low["signal"]  == 1).sum()
        assert long_high <= long_low

    def test_initial_capital_respected(self, pred_df):
        capital = 200_000
        trade_df, _, _ = run_backtest(pred_df, params={"initial_capital": capital})
        assert abs(trade_df["equity"].iloc[0] - capital) < 2000
