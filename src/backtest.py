"""
Trading Simulation & Backtest for Energy Forecasting.

Strategy:
  - Long  electricity futures when forecast demand is high
    (demand_pred > demand_threshold)
  - Short electricity futures when forecast wind is high
    (wind_pred > wind_threshold)
  - Neutral when signals conflict or both thresholds are missed

Risk controls:
  - Fixed position sizing (1 contract = 1 MW·h)
  - Optional stop-loss per trade
  - Transaction cost per MW·h traded

Output:
  - trade_df : per-hour trade log with positions, PnL, and cumulative equity
  - summary  : high-level performance stats (Sharpe, Calmar, max drawdown, …)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# Default strategy parameters
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_PARAMS = {
    "demand_threshold_pct":  0.60,   # long  when demand_pred > 60th percentile
    "wind_threshold_pct":    0.65,   # short when wind_pred   > 65th percentile
    "position_size_mwh":     1.0,    # MW·h per signal
    "transaction_cost_eur":  0.50,   # €/MW·h round-trip cost
    "stop_loss_pct":         0.05,   # 5 % stop-loss per trade (relative to price)
    "initial_capital":    100_000,   # €
}


# ──────────────────────────────────────────────────────────────────────────────
# Signal generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_signals(
    df: pd.DataFrame,
    demand_threshold_pct: float = 0.60,
    wind_threshold_pct: float   = 0.65,
) -> pd.DataFrame:
    """
    Derive trading signals from forecasted demand and wind.

    Returns DataFrame with added columns:
        signal   :  1 (long), -1 (short), 0 (neutral)
        signal_str: human-readable label
    """
    df = df.copy()

    # Dynamic thresholds (rolling 30-day percentile so they adapt over time)
    window = 24 * 30
    df["demand_threshold"] = (
        df["demand_pred"]
        .rolling(window, min_periods=24)
        .quantile(demand_threshold_pct)
        .fillna(df["demand_pred"].quantile(demand_threshold_pct))
    )
    df["wind_threshold"] = (
        df["wind_pred"]
        .rolling(window, min_periods=24)
        .quantile(wind_threshold_pct)
        .fillna(df["wind_pred"].quantile(wind_threshold_pct))
    )

    long_signal  = df["demand_pred"] > df["demand_threshold"]
    short_signal = df["wind_pred"]   > df["wind_threshold"]

    # Priority: if both trigger, use wind (renewables dominate merit order)
    df["signal"] = 0
    df.loc[long_signal,  "signal"] = 1
    df.loc[short_signal, "signal"] = -1   # overrides long if both

    df["signal_str"] = df["signal"].map({1: "LONG", -1: "SHORT", 0: "NEUTRAL"})

    total = len(df)
    longs   = (df["signal"] ==  1).sum()
    shorts  = (df["signal"] == -1).sum()
    neutral = (df["signal"] ==  0).sum()
    print(
        f"[backtest] Signals → LONG: {longs:,} ({longs/total:.1%})  "
        f"SHORT: {shorts:,} ({shorts/total:.1%})  "
        f"NEUTRAL: {neutral:,} ({neutral/total:.1%})"
    )
    return df


# ──────────────────────────────────────────────────────────────────────────────
# PnL computation
# ──────────────────────────────────────────────────────────────────────────────

def compute_pnl(
    df: pd.DataFrame,
    position_size_mwh: float   = 1.0,
    transaction_cost_eur: float = 0.50,
    stop_loss_pct: float        = 0.05,
    initial_capital: float      = 100_000,
) -> pd.DataFrame:
    """
    Compute per-hour and cumulative PnL.

    Logic:
      - The market return for hour t = (price[t] - price[t-1]) / price[t-1]
      - Strategy return = signal[t-1] * market_return * position_size_mwh * price[t-1]
      - Transaction cost deducted on signal change (position change)
      - Stop-loss: if loss on a trade > stop_loss_pct * entry_price → close position

    Returns
    -------
    df with new columns:
        price_return   : hourly log-return of spot price
        gross_pnl      : €  (before costs)
        trade_cost     : €  (transaction cost)
        net_pnl        : €  (after costs)
        cum_pnl        : €  (equity curve)
        equity         : €  (initial_capital + cum_pnl)
        drawdown       : %  (drawdown from equity peak)
        market_cum_pnl : €  (buy-and-hold benchmark)
    """
    df = df.copy()

    price = df["price"].ffill()

    # ── price return ──────────────────────────────────────────────────────────
    df["price_return"] = price.pct_change()

    # ── position (lagged signal to avoid look-ahead) ──────────────────────────
    df["position"] = df["signal"].shift(1).fillna(0)

    # ── gross PnL ─────────────────────────────────────────────────────────────
    df["gross_pnl"] = (
        df["position"]
        * df["price_return"]
        * price.shift(1)
        * position_size_mwh
    ).fillna(0)

    # ── transaction cost ──────────────────────────────────────────────────────
    position_change  = df["position"].diff().abs()
    df["trade_cost"] = position_change * transaction_cost_eur * position_size_mwh
    df["trade_cost"] = df["trade_cost"].fillna(0)

    # ── stop-loss ─────────────────────────────────────────────────────────────
    # Vectorised stop-loss: flag any trade leg where cumulative PnL exceeds limit.
    # We use a simple per-bar check: if gross_pnl < -stop_loss_pct * price * size → stop.
    loss_limit_series = -stop_loss_pct * price.shift(1).fillna(price.median()) * position_size_mwh
    df["stop_loss_triggered"] = (
        (df["position"] != 0) & (df["gross_pnl"] < loss_limit_series)
    )

    # Zero out PnL rows where stop-loss fired
    df.loc[df["stop_loss_triggered"], "gross_pnl"] = 0.0

    # ── net PnL ───────────────────────────────────────────────────────────────
    df["net_pnl"]    = df["gross_pnl"] - df["trade_cost"]
    df["cum_pnl"]    = df["net_pnl"].cumsum()
    df["equity"]     = initial_capital + df["cum_pnl"]
    df["peak_equity"]= df["equity"].cummax()
    df["drawdown"]   = (df["equity"] - df["peak_equity"]) / df["peak_equity"] * 100

    # ── buy-and-hold benchmark ────────────────────────────────────────────────
    df["market_pnl"]     = df["price_return"] * price.shift(1) * position_size_mwh
    df["market_cum_pnl"] = df["market_pnl"].cumsum()

    print(
        f"[backtest] Final equity: €{df['equity'].iloc[-1]:,.0f}  |  "
        f"Max drawdown: {df['drawdown'].min():.1f}%"
    )
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Performance summary
# ──────────────────────────────────────────────────────────────────────────────

def compute_performance_summary(
    df: pd.DataFrame,
    initial_capital: float = 100_000,
    periods_per_year: int  = 8760,  # hourly data
) -> Dict[str, float]:
    """
    Compute portfolio-level performance metrics.

    Returns a dict with:
        total_return_pct, annualised_return_pct, sharpe_ratio, sortino_ratio,
        calmar_ratio, max_drawdown_pct, win_rate_pct, profit_factor,
        total_trades, avg_trade_pnl
    """
    daily_pnl = df["net_pnl"].resample("D").sum()
    returns   = daily_pnl / initial_capital

    total_return   = (df["equity"].iloc[-1] - initial_capital) / initial_capital * 100
    n_years        = len(df) / periods_per_year
    ann_return     = ((1 + total_return / 100) ** (1 / max(n_years, 0.01)) - 1) * 100

    excess = returns - 0  # risk-free ≈ 0
    sharpe = (excess.mean() / excess.std() * np.sqrt(252)) if excess.std() > 0 else 0

    downside = returns[returns < 0]
    sortino  = (
        excess.mean() / downside.std() * np.sqrt(252)
        if downside.std() > 0 else 0
    )

    max_dd    = df["drawdown"].min()
    calmar    = ann_return / abs(max_dd) if max_dd != 0 else 0

    trade_pnls = df.loc[df["position"] != 0, "net_pnl"]
    win_rate   = (trade_pnls > 0).mean() * 100 if len(trade_pnls) > 0 else 0
    gross_wins = trade_pnls[trade_pnls > 0].sum()
    gross_loss = trade_pnls[trade_pnls < 0].abs().sum()
    profit_fac = gross_wins / gross_loss if gross_loss > 0 else np.inf

    n_changes  = df["position"].diff().ne(0).sum()

    summary = {
        "Total Return (%)":        round(total_return, 2),
        "Annualised Return (%)":   round(ann_return,   2),
        "Sharpe Ratio":            round(sharpe,       3),
        "Sortino Ratio":           round(sortino,      3),
        "Calmar Ratio":            round(calmar,       3),
        "Max Drawdown (%)":        round(max_dd,       2),
        "Win Rate (%)":            round(win_rate,     2),
        "Profit Factor":           round(profit_fac,   3),
        "Total Trades":            int(n_changes),
        "Avg Trade PnL (€)":       round(trade_pnls.mean(), 2) if len(trade_pnls) > 0 else 0,
        "Final Equity (€)":        round(df["equity"].iloc[-1], 2),
    }
    return summary


# ──────────────────────────────────────────────────────────────────────────────
# Monthly performance breakdown
# ──────────────────────────────────────────────────────────────────────────────

def monthly_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a pivot table of monthly PnL in € for heatmap visualisation."""
    df = df.copy()
    df["year"]  = df.index.year
    df["month"] = df.index.month
    monthly = df.groupby(["year", "month"])["net_pnl"].sum().reset_index()
    pivot   = monthly.pivot(index="year", columns="month", values="net_pnl")
    pivot.columns = pd.to_datetime(pivot.columns.astype(str).str.zfill(2), format="%m").strftime("%b")
    return pivot.round(0)


# ──────────────────────────────────────────────────────────────────────────────
# Public backtest runner
# ──────────────────────────────────────────────────────────────────────────────

def run_backtest(
    df: pd.DataFrame,
    params: Optional[Dict] = None,
) -> Tuple[pd.DataFrame, Dict, pd.DataFrame]:
    """
    End-to-end backtest runner.

    Parameters
    ----------
    df     : DataFrame with demand_pred, wind_pred, price columns
    params : strategy parameters (uses DEFAULT_PARAMS if None)

    Returns
    -------
    trade_df   : full per-hour trade log
    summary    : performance summary dict
    monthly_df : monthly PnL pivot table
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    # Must have predictions
    required = ["demand_pred", "wind_pred", "price"]
    missing  = [c for c in required if c not in df.columns or df[c].isna().all()]
    if missing:
        raise ValueError(f"[backtest] Missing required columns: {missing}")

    df_signals = generate_signals(
        df,
        demand_threshold_pct=p["demand_threshold_pct"],
        wind_threshold_pct=p["wind_threshold_pct"],
    )
    trade_df  = compute_pnl(
        df_signals,
        position_size_mwh=p["position_size_mwh"],
        transaction_cost_eur=p["transaction_cost_eur"],
        stop_loss_pct=p["stop_loss_pct"],
        initial_capital=p["initial_capital"],
    )
    summary    = compute_performance_summary(trade_df, p["initial_capital"])
    monthly_df = monthly_returns(trade_df)

    print("\n[backtest] ── Performance Summary ──────────────────────────────────")
    for k, v in summary.items():
        print(f"  {k:<30} {v}")

    return trade_df, summary, monthly_df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_pipeline import load_processed
    from src.features      import build_features, get_feature_cols
    from src.model         import ModelRegistry

    df_proc = load_processed()
    df_feat = build_features(df_proc)

    registry = ModelRegistry()
    registry.train_all(df_feat, get_feature_cols("demand"), get_feature_cols("wind"))
    df_preds = registry.predict_full(df_feat)

    trade_df, summary, monthly_df = run_backtest(df_preds)
    print(monthly_df)
