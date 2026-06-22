"""
app.py — Streamlit Web Dashboard
Energy Demand & Wind Forecasting + Trading Simulation

Sections:
  0. Sidebar    — controls & run pipeline
  1. Overview   — KPI cards + market summary
  2. Forecast   — Demand & Wind actual vs predicted
  3. EDA        — Correlation heatmap, distributions, seasonality
  4. Trading    — Signal map, PnL chart, performance scorecard
  5. AI Insights — LLM-generated market intelligence
"""

import sys
import time
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.data_pipeline import run_pipeline, save_processed
from src.features      import build_features, get_feature_cols
from src.model         import ModelRegistry
from src.backtest      import run_backtest, DEFAULT_PARAMS
from src.llm_agent     import generate_insights


# ════════════════════════════════════════════════════════════════════════════════
# Page config & global styling
# ════════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="⚡ Energy Forecasting & Trading",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google font ─────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Background & base ───────────────────────────────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1526 50%, #0a1020 100%);
    color: #e2e8f0;
}

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1526 0%, #111827 100%);
    border-right: 1px solid rgba(99,179,237,0.15);
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] p {
    color: #94a3b8 !important;
}

/* ── KPI metric cards ────────────────────────────────────────────────────── */
.kpi-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.45) 0%, rgba(15, 23, 42, 0.6) 100%);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(99, 179, 237, 0.25);
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.3s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.3s ease, border-color 0.3s ease;
}
.kpi-card:hover {
    transform: translateY(-4px);
    border-color: rgba(99, 179, 237, 0.5);
    box-shadow: 0 12px 40px rgba(99, 179, 237, 0.3);
}
.kpi-label  { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }
.kpi-value  { font-size: 28px; font-weight: 700; color: #63b3ed; line-height: 1; }
.kpi-delta  { font-size: 12px; color: #4ade80; margin-top: 4px; }
.kpi-delta.neg { color: #f87171; }

/* ── Section headers ─────────────────────────────────────────────────────── */
.section-header {
    font-size: 22px;
    font-weight: 700;
    color: #e2e8f0;
    margin: 24px 0 4px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid rgba(99,179,237,0.3);
}
.section-sub {
    font-size: 13px;
    color: #64748b;
    margin-bottom: 20px;
}

/* ── Metric scorecard table ──────────────────────────────────────────────── */
.scorecard {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}
.scorecard th {
    background: rgba(99,179,237,0.15);
    color: #63b3ed;
    padding: 8px 12px;
    text-align: left;
    border-bottom: 1px solid rgba(99,179,237,0.2);
}
.scorecard td {
    padding: 7px 12px;
    border-bottom: 1px solid rgba(30,41,59,0.6);
    color: #cbd5e1;
}
.scorecard tr:hover td { background: rgba(99,179,237,0.08); }

/* ── Insight box ─────────────────────────────────────────────────────────── */
.insight-box {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.45) 0%, rgba(15, 23, 42, 0.6) 100%);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(99, 179, 237, 0.25);
    border-left: 5px solid #63b3ed;
    border-radius: 12px;
    padding: 20px 24px;
    margin: 12px 0;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
}

/* ── Plotly container ────────────────────────────────────────────────────── */
.plotly-container {
    background: rgba(15,23,42,0.6);
    border: 1px solid rgba(99,179,237,0.15);
    border-radius: 12px;
    overflow: hidden;
}

/* ── Pills / badges ──────────────────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 600;
}
.badge-long    { background: rgba(74,222,128,0.15); color: #4ade80; border: 1px solid rgba(74,222,128,0.3); }
.badge-short   { background: rgba(248,113,113,0.15); color: #f87171; border: 1px solid rgba(248,113,113,0.3); }
.badge-neutral { background: rgba(100,116,139,0.15); color: #94a3b8; border: 1px solid rgba(100,116,139,0.3); }

/* ── Streamlit overrides ─────────────────────────────────────────────────── */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.3) 0%, rgba(15, 23, 42, 0.45) 100%) !important;
    backdrop-filter: blur(8px) !important;
    -webkit-backdrop-filter: blur(8px) !important;
    border: 1px solid rgba(99, 179, 237, 0.15) !important;
    border-radius: 12px !important;
    padding: 16px !important;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1) !important;
}
div[data-testid="stMetric"] label { color: #94a3b8 !important; }
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    color: #63b3ed !important;
    font-size: 24px !important;
    font-weight: 700 !important;
}
div.stButton > button {
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
    width: 100%;
}
div.stButton > button:hover {
    background: linear-gradient(135deg, #3b82f6, #2563eb);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(37,99,235,0.4);
}

/* ── Progress / spinner ─────────────────────────────────────────────────── */
.stSpinner > div { border-top-color: #63b3ed !important; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# Plotly theme helper
# ════════════════════════════════════════════════════════════════════════════════

DARK_LAYOUT = dict(
    paper_bgcolor="rgba(10,14,26,0)",
    plot_bgcolor="rgba(10,14,26,0)",
    font=dict(family="Inter", color="#94a3b8"),
    xaxis=dict(gridcolor="rgba(99,179,237,0.1)", linecolor="rgba(99,179,237,0.2)"),
    yaxis=dict(gridcolor="rgba(99,179,237,0.1)", linecolor="rgba(99,179,237,0.2)"),
    legend=dict(bgcolor="rgba(15,23,42,0.8)", bordercolor="rgba(99,179,237,0.2)", borderwidth=1),
    margin=dict(l=20, r=20, t=50, b=20),
)

COLOR_DEMAND  = "#63b3ed"   # blue
COLOR_PRED    = "#f6ad55"   # orange
COLOR_WIND    = "#4ade80"   # green
COLOR_WIND_P  = "#a78bfa"   # purple
COLOR_PRICE   = "#fb7185"   # pink/red
COLOR_EQUITY  = "#34d399"   # teal
COLOR_MARKET  = "#64748b"   # grey
COLOR_LONG    = "#4ade80"
COLOR_SHORT   = "#f87171"
COLOR_NEUTRAL = "#475569"


def apply_dark(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(title_text=title, title_font_size=15, height=height, **DARK_LAYOUT)
    return fig


# ════════════════════════════════════════════════════════════════════════════════
# Cache: data & model loading
# ════════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_or_run_pipeline(force: bool = False) -> pd.DataFrame:
    """Load the processed + predicted dataset (regenerate if needed)."""
    pred_path = ROOT / "data" / "processed" / "energy_predictions.csv"
    if pred_path.exists() and not force:
        df = pd.read_csv(pred_path, index_col="timestamp", parse_dates=True)
        return df
    # Run full pipeline
    df_proc  = run_pipeline(force_regenerate=force)
    df_feat  = build_features(df_proc)
    demand_f = [c for c in get_feature_cols("demand") if c in df_feat.columns]
    wind_f   = [c for c in get_feature_cols("wind")   if c in df_feat.columns]
    registry = ModelRegistry()
    registry.train_all(df_feat, demand_f, wind_f, save_models=True)
    df_pred  = registry.predict_full(df_feat)
    save_processed(df_pred, "energy_predictions.csv")
    return df_pred


@st.cache_data(show_spinner=False)
def load_backtest(df: pd.DataFrame, params_json: str) -> tuple:
    params = json.loads(params_json)
    trade_df, summary, monthly_df = run_backtest(df, params)
    return trade_df, summary, monthly_df


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    metrics_path = ROOT / "data" / "models" / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            return json.load(f)
    return {}


@st.cache_data(show_spinner=False)
def load_llm_insights(df_hash: int, use_openai: bool) -> str:
    cached = ROOT / "data" / "processed" / "llm_insights.md"
    if cached.exists() and not use_openai:
        return cached.read_text(encoding="utf-8")
    return generate_insights(st.session_state.get("df"), use_openai=use_openai)


# ════════════════════════════════════════════════════════════════════════════════
# Sidebar
# ════════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 12px 0;'>
      <div style='font-size:36px;'>⚡</div>
      <div style='font-size:18px; font-weight:700; color:#63b3ed;'>EnergyForge</div>
      <div style='font-size:11px; color:#475569; margin-top:2px;'>ML Forecasting & Trading</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Pipeline control ──────────────────────────────────────────────────────
    st.markdown("**🔧 Pipeline Control**")
    run_pipeline_btn = st.button("🚀 Run Full Pipeline", key="run_btn")
    force_regen = st.checkbox("Force regenerate data", value=False)

    st.divider()

    # ── Date filter ───────────────────────────────────────────────────────────
    st.markdown("**📅 Date Range**")
    date_options = {
        "Last 30 days":  30,
        "Last 90 days":  90,
        "Last 180 days": 180,
        "Last 365 days": 365,
        "Full dataset":  9999,
    }
    selected_range = st.selectbox("View period", list(date_options.keys()), index=2)

    st.divider()

    # ── Strategy parameters ───────────────────────────────────────────────────
    st.markdown("**💰 Trading Strategy**")
    demand_thr = st.slider("Demand threshold (%ile)", 40, 85, 60, step=5) / 100
    wind_thr   = st.slider("Wind threshold (%ile)",   40, 85, 65, step=5) / 100
    pos_size   = st.slider("Position size (MW·h)",     1, 10,  1, step=1)
    stop_loss  = st.slider("Stop-loss (%)",             1, 15,  5, step=1) / 100
    tx_cost    = st.slider("Transaction cost (€/MWh)", 0.0, 5.0, 0.5, step=0.25)

    st.divider()

    # ── LLM settings ──────────────────────────────────────────────────────────
    st.markdown("**🤖 AI Insights**")
    use_openai = st.toggle("Use OpenAI API", value=False)
    if use_openai:
        api_key_input = st.text_input("OpenAI API Key", type="password")
        if api_key_input:
            import os; os.environ["OPENAI_API_KEY"] = api_key_input

    regen_insights = st.button("🔄 Refresh AI Insights", key="regen_insights")

    st.divider()
    st.markdown(
        "<div style='font-size:10px; color:#334155; text-align:center;'>"
        "Built with Python · XGBoost · Streamlit<br>Portfolio Project · 2024"
        "</div>",
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════════
# Load data
# ════════════════════════════════════════════════════════════════════════════════

# Run pipeline if button pressed
if run_pipeline_btn:
    st.cache_data.clear()
    with st.spinner("⚡ Running full ML pipeline… this takes ~60 seconds on first run"):
        df_full = load_or_run_pipeline(force=force_regen)
    st.success("✅ Pipeline complete!")
else:
    with st.spinner("Loading data…"):
        df_full = load_or_run_pipeline(force=False)

st.session_state["df"] = df_full

# ── Apply date filter ─────────────────────────────────────────────────────────
n_days = date_options[selected_range]
if n_days < 9999:
    cutoff = df_full.index.max() - pd.Timedelta(days=n_days)
    df = df_full[df_full.index >= cutoff].copy()
else:
    df = df_full.copy()

# ── Build backtest ────────────────────────────────────────────────────────────
bt_params = {
    **DEFAULT_PARAMS,
    "demand_threshold_pct": demand_thr,
    "wind_threshold_pct":   wind_thr,
    "position_size_mwh":    float(pos_size),
    "stop_loss_pct":        stop_loss,
    "transaction_cost_eur": tx_cost,
}
try:
    trade_df, bt_summary, monthly_pnl = load_backtest(df, json.dumps(bt_params))
except Exception as e:
    st.error(f"Backtest failed: {e}")
    trade_df    = df.copy()
    bt_summary  = {}
    monthly_pnl = pd.DataFrame()

metrics = load_metrics()


# ════════════════════════════════════════════════════════════════════════════════
# Page header
# ════════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div style='
    background: linear-gradient(135deg, rgba(37,99,235,0.15) 0%, rgba(99,179,237,0.08) 100%);
    border: 1px solid rgba(99,179,237,0.25);
    border-radius: 20px;
    padding: 32px 40px;
    margin-bottom: 28px;
'>
    <h1 style='color:#e2e8f0; font-size:32px; margin:0; font-weight:800;'>
        ⚡ Energy Demand & Wind Forecasting
    </h1>
    <p style='color:#63b3ed; margin:6px 0 0 0; font-size:16px;'>
        ML-Powered Electricity Market Intelligence & Trading Simulation
    </p>
    <p style='color:#475569; margin:4px 0 0 0; font-size:12px;'>
        XGBoost · Time-series Feature Engineering · Quantitative Trading · LLM Insights
    </p>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB NAVIGATION
# ════════════════════════════════════════════════════════════════════════════════

tab_overview, tab_forecast, tab_eda, tab_trading, tab_insights, tab_simulator = st.tabs([
    "📊 Overview",
    "🔮 Forecast",
    "🔬 EDA",
    "💰 Trading",
    "🤖 AI Insights",
    "🎮 Scenario Simulator"
])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════════

with tab_overview:
    # ── KPI row ───────────────────────────────────────────────────────────────
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    kpis = [
        ("⚡ Avg Demand",    f"{df['demand'].mean():,.0f}", "MW",     col1),
        ("💨 Avg Wind",      f"{df['wind'].mean():,.0f}",   "MW",     col2),
        ("💶 Avg Price",     f"€{df['price'].mean():.1f}", "/MWh",   col3),
        ("🌡️ Avg Temp",     f"{df['temperature'].mean():.1f}", "°C", col4),
        ("📅 Data Hours",    f"{len(df):,}",               "hrs",    col5),
        ("📈 Date Range",    f"{(df.index.max()-df.index.min()).days}", "days", col6),
    ]
    for label, value, unit, col in kpis:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-delta">{unit}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Main overview chart ───────────────────────────────────────────────────
    col_left, col_right = st.columns([3, 2])

    with col_left:
        daily = df[["demand", "wind", "price"]].resample("D").mean()
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            vertical_spacing=0.05,
                            row_heights=[0.65, 0.35])
        fig.add_trace(go.Scatter(
            x=daily.index, y=daily["demand"],
            name="Demand (MW)", line=dict(color=COLOR_DEMAND, width=1.5),
            fill="tozeroy", fillcolor="rgba(99,179,237,0.08)"
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=daily.index, y=daily["wind"],
            name="Wind (MW)", line=dict(color=COLOR_WIND, width=1.2),
            fill="tozeroy", fillcolor="rgba(74,222,128,0.07)"
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=daily.index, y=daily["price"],
            name="Price (€/MWh)", line=dict(color=COLOR_PRICE, width=1.2),
        ), row=2, col=1)
        fig.update_yaxes(title_text="MW", row=1, col=1)
        fig.update_yaxes(title_text="€/MWh", row=2, col=1)
        apply_dark(fig, "📈 Daily Market Overview", height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        # ── Demand by hour heatmap ──────────────────────────────────────────
        hourly_monthly = (
            df.assign(hour=df.index.hour, month=df.index.month)
            .groupby(["month", "hour"])["demand"]
            .mean()
            .unstack(level=0)
            .round(0)
        )
        month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"]
        fig2 = go.Figure(go.Heatmap(
            z=hourly_monthly.values,
            x=[month_labels[m-1] for m in hourly_monthly.columns],
            y=[f"{h:02d}:00" for h in hourly_monthly.index],
            colorscale="Viridis",
            colorbar=dict(title="MW", tickfont=dict(color="#94a3b8")),
            hovertemplate="Month: %{x}<br>Hour: %{y}<br>Demand: %{z:.0f} MW<extra></extra>",
        ))
        apply_dark(fig2, "🌡 Demand Heatmap (Hour × Month)", height=420)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Model metrics ─────────────────────────────────────────────────────────
    if metrics:
        st.markdown('<div class="section-header">📐 Model Performance</div>', unsafe_allow_html=True)
        cols_m = st.columns(4)
        metric_cards = []
        for target, model_dict in metrics.items():
            for model_name, met in model_dict.items():
                metric_cards.append((target.capitalize(), model_name, met))

        for i, (target, model_name, met) in enumerate(metric_cards):
            with cols_m[i % 4]:
                improvement = ""
                # Compare XGB vs Baseline
                if model_name == "XGBoost" and "Baseline" in metrics.get(target.lower(), {}):
                    bl_mae = metrics[target.lower()]["Baseline"]["MAE"]
                    xgb_mae = met["MAE"]
                    pct_imp = (bl_mae - xgb_mae) / bl_mae * 100
                    improvement = f"▲ {pct_imp:.1f}% vs Baseline"
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label">{target} · {model_name}</div>
                    <div class="kpi-value" style='font-size:20px;'>MAE: {met['MAE']:.0f}</div>
                    <div class="kpi-delta">RMSE {met['RMSE']:.0f} | MAPE {met['MAPE_pct']:.1f}%</div>
                    <div style='font-size:11px; color:#4ade80; margin-top:4px;'>{improvement}</div>
                </div>
                """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — FORECAST
# ════════════════════════════════════════════════════════════════════════════════

with tab_forecast:
    st.markdown('<div class="section-header">🔮 Demand & Wind Forecast</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">XGBoost vs 24h Baseline — last 14 days shown by default</div>', unsafe_allow_html=True)

    # ── Controls ──────────────────────────────────────────────────────────────
    fc_col1, fc_col2 = st.columns([1, 3])
    with fc_col1:
        view_days = st.selectbox("Forecast view window", [7, 14, 30, 60], index=1)
        resample_freq = st.selectbox("Resample", ["1h", "6h", "12h", "1D"], index=0)

    # Filter
    fc_cut = df.index.max() - pd.Timedelta(days=view_days)
    df_fc  = df[df.index >= fc_cut].resample(resample_freq).mean()

    # ── Demand chart ──────────────────────────────────────────────────────────
    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter(
        x=df_fc.index, y=df_fc["demand"],
        name="Actual Demand",
        line=dict(color=COLOR_DEMAND, width=2),
    ))
    if "demand_pred" in df_fc.columns:
        fig_d.add_trace(go.Scatter(
            x=df_fc.index, y=df_fc["demand_pred"],
            name="XGBoost Forecast",
            line=dict(color=COLOR_PRED, width=2, dash="dash"),
        ))
    if "demand_baseline" in df_fc.columns:
        fig_d.add_trace(go.Scatter(
            x=df_fc.index, y=df_fc["demand_baseline"],
            name="Baseline (24h lag)",
            line=dict(color="#475569", width=1.5, dash="dot"),
        ))
        # Confidence shading (±1 std of residuals)
        if "demand_pred" in df_fc.columns:
            resid_std = (df["demand_pred"] - df["demand"]).dropna().std()
            fig_d.add_trace(go.Scatter(
                x=pd.concat([df_fc.index.to_series(), df_fc.index.to_series()[::-1]]),
                y=pd.concat([
                    df_fc["demand_pred"] + resid_std,
                    (df_fc["demand_pred"] - resid_std)[::-1]
                ]),
                fill="toself",
                fillcolor="rgba(246,173,85,0.1)",
                line=dict(color="rgba(255,255,255,0)"),
                name="±1σ Confidence",
                showlegend=True,
            ))
    fig_d.update_yaxes(title_text="MW")
    apply_dark(fig_d, "⚡ Electricity Demand Forecast", height=380)
    st.plotly_chart(fig_d, use_container_width=True)

    # ── Wind chart ────────────────────────────────────────────────────────────
    fig_w = go.Figure()
    fig_w.add_trace(go.Scatter(
        x=df_fc.index, y=df_fc["wind"],
        name="Actual Wind",
        line=dict(color=COLOR_WIND, width=2),
        fill="tozeroy", fillcolor="rgba(74,222,128,0.08)",
    ))
    if "wind_pred" in df_fc.columns:
        fig_w.add_trace(go.Scatter(
            x=df_fc.index, y=df_fc["wind_pred"],
            name="XGBoost Forecast",
            line=dict(color=COLOR_WIND_P, width=2, dash="dash"),
        ))
    if "wind_baseline" in df_fc.columns:
        fig_w.add_trace(go.Scatter(
            x=df_fc.index, y=df_fc["wind_baseline"],
            name="Baseline (24h lag)",
            line=dict(color="#475569", width=1.5, dash="dot"),
        ))
    fig_w.update_yaxes(title_text="MW")
    apply_dark(fig_w, "💨 Wind Generation Forecast", height=380)
    st.plotly_chart(fig_w, use_container_width=True)

    # ── Scatter actual vs predicted ───────────────────────────────────────────
    col_s1, col_s2 = st.columns(2)
    for col_sc, target, color, pred_col in [
        (col_s1, "demand", COLOR_PRED,   "demand_pred"),
        (col_s2, "wind",   COLOR_WIND_P, "wind_pred"),
    ]:
        with col_sc:
            if pred_col in df.columns:
                mask = df[[target, pred_col]].notna().all(axis=1)
                sample = df[mask].sample(min(2000, mask.sum()), random_state=42)
                # R² 
                corr_val = sample[target].corr(sample[pred_col])
                r2 = corr_val ** 2
                fig_sc = go.Figure()
                fig_sc.add_trace(go.Scattergl(
                    x=sample[target], y=sample[pred_col],
                    mode="markers",
                    marker=dict(color=color, size=3, opacity=0.5),
                    name="Predictions",
                ))
                # Perfect prediction line
                mn = sample[target].min(); mx = sample[target].max()
                fig_sc.add_trace(go.Scatter(
                    x=[mn, mx], y=[mn, mx],
                    mode="lines",
                    line=dict(color="white", dash="dash", width=1),
                    name="Perfect Forecast",
                ))
                apply_dark(fig_sc, f"Actual vs Predicted — {target.capitalize()} (R²={r2:.3f})", height=340)
                st.plotly_chart(fig_sc, use_container_width=True)

    # ── Feature importance ────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔍 Feature Importance</div>', unsafe_allow_html=True)
    col_fi1, col_fi2 = st.columns(2)

    fi_path_d = ROOT / "data" / "models" / "xgb_demand.pkl"
    fi_path_w = ROOT / "data" / "models" / "xgb_wind.pkl"

    for col_fi, pkl_path, label, color in [
        (col_fi1, fi_path_d, "Demand", COLOR_DEMAND),
        (col_fi2, fi_path_w, "Wind",   COLOR_WIND),
    ]:
        with col_fi:
            if pkl_path.exists():
                import pickle
                with open(pkl_path, "rb") as f:
                    mdl = pickle.load(f)
                fi = mdl.feature_importance(top_n=15)
                fig_fi = go.Figure(go.Bar(
                    x=fi["importance"],
                    y=fi["feature"],
                    orientation="h",
                    marker=dict(
                        color=fi["importance"],
                        colorscale=[[0, "rgba(99,179,237,0.3)"], [1, color]],
                    ),
                ))
                fig_fi.update_layout(yaxis=dict(autorange="reversed"))
                apply_dark(fig_fi, f"Top 15 Features — {label} Model", height=420)
                st.plotly_chart(fig_fi, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — EDA
# ════════════════════════════════════════════════════════════════════════════════

with tab_eda:
    st.markdown('<div class="section-header">🔬 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    # ── Correlation heatmap ───────────────────────────────────────────────────
    num_cols = ["demand", "wind", "solar", "temperature", "price"]
    num_cols = [c for c in num_cols if c in df.columns]
    corr_mat = df[num_cols].corr().round(3)

    fig_corr = go.Figure(go.Heatmap(
        z=corr_mat.values,
        x=corr_mat.columns.tolist(),
        y=corr_mat.index.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=corr_mat.values.round(2),
        texttemplate="%{text}",
        textfont=dict(size=12, color="white"),
        colorbar=dict(tickfont=dict(color="#94a3b8")),
        hovertemplate="%{y} ↔ %{x}<br>r = %{z:.3f}<extra></extra>",
    ))
    apply_dark(fig_corr, "📊 Pearson Correlation Matrix", height=380)
    st.plotly_chart(fig_corr, use_container_width=True)

    # ── Distributions ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Feature Distributions</div>', unsafe_allow_html=True)
    dist_cols = st.columns(len(num_cols))
    for col_d, var in zip(dist_cols, num_cols):
        with col_d:
            fig_hist = go.Figure(go.Histogram(
                x=df[var],
                nbinsx=60,
                marker=dict(color=COLOR_DEMAND, line=dict(color="rgba(0,0,0,0)", width=0)),
                opacity=0.85,
                name=var,
            ))
            apply_dark(fig_hist, var.capitalize(), height=220)
            fig_hist.update_layout(margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
            st.plotly_chart(fig_hist, use_container_width=True)

    # ── Seasonality ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🌙 Seasonality Analysis</div>', unsafe_allow_html=True)
    season_col1, season_col2 = st.columns(2)

    with season_col1:
        # Hourly demand profile
        hourly_demand = df.groupby(df.index.hour)["demand"].agg(["mean", "std"]).reset_index()
        hourly_demand.columns = ["hour", "mean", "std"]
        fig_hour = go.Figure()
        fig_hour.add_trace(go.Scatter(
            x=hourly_demand["hour"], y=hourly_demand["mean"] + hourly_demand["std"],
            fill=None, mode="lines", line=dict(color="rgba(99,179,237,0)"), showlegend=False,
        ))
        fig_hour.add_trace(go.Scatter(
            x=hourly_demand["hour"], y=hourly_demand["mean"] - hourly_demand["std"],
            fill="tonexty", mode="lines", line=dict(color="rgba(99,179,237,0)"),
            fillcolor="rgba(99,179,237,0.15)", name="±1σ",
        ))
        fig_hour.add_trace(go.Scatter(
            x=hourly_demand["hour"], y=hourly_demand["mean"],
            mode="lines+markers", name="Mean Demand",
            line=dict(color=COLOR_DEMAND, width=2.5),
            marker=dict(size=5),
        ))
        fig_hour.update_xaxes(title_text="Hour of Day", tickvals=list(range(0, 24, 3)))
        fig_hour.update_yaxes(title_text="MW")
        apply_dark(fig_hour, "⏰ Diurnal Demand Profile", height=320)
        st.plotly_chart(fig_hour, use_container_width=True)

    with season_col2:
        # Monthly average demand and wind
        monthly_stats = (
            df[["demand", "wind"]]
            .resample("ME")
            .mean()
            .reset_index()
        )
        monthly_stats["month_label"] = monthly_stats["timestamp"].dt.strftime("%Y-%m")
        fig_monthly = go.Figure()
        fig_monthly.add_trace(go.Bar(
            x=monthly_stats["month_label"],
            y=monthly_stats["demand"],
            name="Demand (MW)",
            marker=dict(color=COLOR_DEMAND, opacity=0.8),
        ))
        fig_monthly.add_trace(go.Scatter(
            x=monthly_stats["month_label"],
            y=monthly_stats["wind"],
            name="Wind (MW)", mode="lines+markers",
            line=dict(color=COLOR_WIND, width=2),
            yaxis="y2",
        ))
        fig_monthly.update_layout(
            yaxis2=dict(
                overlaying="y",
                side="right",
                title="Wind (MW)",
                gridcolor="rgba(99,179,237,0.05)",
            ),
            yaxis=dict(title="Demand (MW)"),
        )
        apply_dark(fig_monthly, "📅 Monthly Demand & Wind Averages", height=320)
        st.plotly_chart(fig_monthly, use_container_width=True)

    # ── Weekly patterns ───────────────────────────────────────────────────────
    weekday_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    wd_demand = df.groupby(df.index.dayofweek)["demand"].mean().reset_index()
    wd_price  = df.groupby(df.index.dayofweek)["price"].mean().reset_index()

    fig_wd = go.Figure()
    fig_wd.add_trace(go.Bar(
        x=[weekday_labels[i] for i in wd_demand["timestamp"]],
        y=wd_demand["demand"],
        name="Avg Demand",
        marker=dict(
            color=wd_demand["demand"],
            colorscale=[[0, "rgba(99,179,237,0.4)"], [1, COLOR_DEMAND]],
        ),
    ))
    fig_wd.add_trace(go.Scatter(
        x=[weekday_labels[i] for i in wd_price["timestamp"]],
        y=wd_price["price"],
        name="Avg Price (€/MWh)",
        mode="lines+markers",
        line=dict(color=COLOR_PRICE, width=2),
        yaxis="y2",
    ))
    fig_wd.update_layout(
    yaxis2=dict(
        overlaying="y",
        side="right",
        title=dict(
            text="€/MWh",
            font=dict(color=COLOR_PRICE)
            )
        )
    )
    apply_dark(fig_wd, "📆 Weekly Demand & Price Pattern", height=300)
    st.plotly_chart(fig_wd, use_container_width=True)

    # ── Price vs Renewables scatter ────────────────────────────────────────────
    st.markdown('<div class="section-header">💶 Price Formation Analysis</div>', unsafe_allow_html=True)
    pf_col1, pf_col2 = st.columns(2)

    with pf_col1:
        if "renewable_penetration" in df.columns:
            sample_pf = df[["renewable_penetration", "price"]].dropna()
            sample_size = min(3000, len(sample_pf))
            sample_pf = sample_pf.sample(sample_size, random_state=1)
        else:
            sample_pf = df[["demand", "price"]].dropna()
            sample_size = min(3000, len(sample_pf))
            sample_pf = sample_pf.sample(sample_size, random_state=1)
            sample_pf.columns = ["renewable_penetration", "price"]

        fig_pf = go.Figure(go.Scattergl(
            x=sample_pf["renewable_penetration"],
            y=sample_pf["price"],
            mode="markers",
            marker=dict(
                color=sample_pf["price"],
                colorscale="Plasma",
                size=3,
                opacity=0.6,
                colorbar=dict(title="€/MWh", tickfont=dict(color="#94a3b8")),
            ),
        ))
        fig_pf.update_xaxes(title_text="Renewable Penetration (MW renewable / MW demand)")
        fig_pf.update_yaxes(title_text="Spot Price (€/MWh)")
        apply_dark(fig_pf, "Merit Order Effect: Renewables vs Price", height=340)
        st.plotly_chart(fig_pf, use_container_width=True)

    with pf_col2:
        # Demand vs Price coloured by Wind
        df_dpw = df[["demand", "price", "wind"]].dropna()
        sample_size_dpw = min(3000, len(df_dpw))
        sample_dpw = df_dpw.sample(sample_size_dpw, random_state=2)
        fig_dpw = go.Figure(go.Scattergl(
            x=sample_dpw["demand"],
            y=sample_dpw["price"],
            mode="markers",
            marker=dict(
                color=sample_dpw["wind"],
                colorscale="Viridis",
                size=3,
                opacity=0.6,
                colorbar=dict(title="Wind (MW)", tickfont=dict(color="#94a3b8")),
            ),
        ))
        fig_dpw.update_xaxes(title_text="Electricity Demand (MW)")
        fig_dpw.update_yaxes(title_text="Spot Price (€/MWh)")
        apply_dark(fig_dpw, "Demand vs Price (colour = Wind Generation)", height=340)
        st.plotly_chart(fig_dpw, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — TRADING
# ════════════════════════════════════════════════════════════════════════════════

with tab_trading:
    st.markdown('<div class="section-header">💰 Trading Strategy Performance</div>', unsafe_allow_html=True)

    if not trade_df.empty and "cum_pnl" in trade_df.columns:

        # ── Performance KPIs ─────────────────────────────────────────────────
        kpi_keys = [
            ("Total Return (%)",       "📈"),
            ("Sharpe Ratio",           "⚡"),
            ("Max Drawdown (%)",       "📉"),
            ("Win Rate (%)",           "🎯"),
            ("Profit Factor",          "💪"),
            ("Final Equity (€)",       "💰"),
        ]
        trade_kpi_cols = st.columns(len(kpi_keys))
        for col_k, (k, icon) in zip(trade_kpi_cols, kpi_keys):
            v = bt_summary.get(k, "N/A")
            is_negative = isinstance(v, (int, float)) and v < 0 and "Drawdown" not in k
            color = "#f87171" if ("Drawdown" in k and isinstance(v, (int, float)) and v < -5) else "#4ade80"
            if k == "Final Equity (€)":
                display = f"€{v:,.0f}" if isinstance(v, (int, float)) else str(v)
            elif "%" in k or k in ["Sharpe Ratio", "Sortino Ratio", "Calmar Ratio"]:
                display = f"{v:.2f}" if isinstance(v, (int, float)) else str(v)
            else:
                display = f"{v:.2f}" if isinstance(v, (int, float)) else str(v)
            with col_k:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label">{icon} {k}</div>
                    <div class="kpi-value" style='color:{color}; font-size:22px;'>{display}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Cumulative PnL chart ──────────────────────────────────────────────
        daily_trade = trade_df[["cum_pnl", "market_cum_pnl", "equity"]].resample("D").last().dropna()
        fig_pnl = go.Figure()
        fig_pnl.add_trace(go.Scatter(
            x=daily_trade.index, y=daily_trade["equity"],
            name="Strategy Equity (€)",
            line=dict(color=COLOR_EQUITY, width=2.5),
            fill="tozeroy", fillcolor="rgba(52,211,153,0.08)",
        ))
        fig_pnl.add_trace(go.Scatter(
            x=daily_trade.index,
            y=DEFAULT_PARAMS["initial_capital"] + daily_trade["market_cum_pnl"],
            name="Buy & Hold Benchmark",
            line=dict(color=COLOR_MARKET, width=1.5, dash="dash"),
        ))
        fig_pnl.add_hline(
            y=DEFAULT_PARAMS["initial_capital"],
            line=dict(color="rgba(255,255,255,0.3)", dash="dot", width=1),
            annotation_text="Initial Capital",
        )
        fig_pnl.update_yaxes(title_text="Portfolio Value (€)")
        apply_dark(fig_pnl, "📈 Cumulative PnL — Strategy vs Buy & Hold", height=400)
        st.plotly_chart(fig_pnl, use_container_width=True)

        # ── Signal distribution + Drawdown ────────────────────────────────────
        sig_col, dd_col = st.columns(2)

        with sig_col:
            if "signal" in trade_df.columns:
                sig_counts = trade_df["signal"].map({1: "LONG", -1: "SHORT", 0: "NEUTRAL"}).value_counts()
                fig_sig = go.Figure(go.Pie(
                    labels=sig_counts.index.tolist(),
                    values=sig_counts.values,
                    hole=0.5,
                    marker=dict(colors=[COLOR_LONG, COLOR_SHORT, COLOR_NEUTRAL]),
                    textfont=dict(color="white", size=13),
                    textinfo="label+percent",
                ))
                apply_dark(fig_sig, "📊 Signal Distribution", height=300)
                st.plotly_chart(fig_sig, use_container_width=True)

        with dd_col:
            if "drawdown" in trade_df.columns:
                daily_dd = trade_df["drawdown"].resample("D").min()
                fig_dd = go.Figure()
                fig_dd.add_trace(go.Scatter(
                    x=daily_dd.index, y=daily_dd,
                    fill="tozeroy",
                    fillcolor="rgba(248,113,113,0.15)",
                    line=dict(color=COLOR_SHORT, width=1.5),
                    name="Drawdown (%)",
                ))
                fig_dd.update_yaxes(title_text="Drawdown (%)")
                apply_dark(fig_dd, "📉 Strategy Drawdown", height=300)
                st.plotly_chart(fig_dd, use_container_width=True)

        # ── Monthly PnL heatmap ───────────────────────────────────────────────
        if not monthly_pnl.empty:
            st.markdown('<div class="section-header">📅 Monthly PnL Heatmap</div>', unsafe_allow_html=True)
            fig_mheat = go.Figure(go.Heatmap(
                z=monthly_pnl.values,
                x=monthly_pnl.columns.tolist(),
                y=monthly_pnl.index.tolist(),
                colorscale="RdYlGn",
                zmid=0,
                text=monthly_pnl.values,
                texttemplate="€%{text:,.0f}",
                textfont=dict(size=10, color="white"),
                colorbar=dict(title="PnL (€)", tickfont=dict(color="#94a3b8")),
                hovertemplate="%{y} %{x}<br>PnL: €%{z:,.0f}<extra></extra>",
            ))
            apply_dark(fig_mheat, "Monthly PnL Breakdown (€)", height=280)
            st.plotly_chart(fig_mheat, use_container_width=True)

        # ── Daily net PnL bar chart ───────────────────────────────────────────
        daily_net = trade_df["net_pnl"].resample("D").sum()
        fig_daily = go.Figure(go.Bar(
            x=daily_net.index,
            y=daily_net.values,
            marker=dict(
                color=np.where(daily_net.values >= 0, COLOR_LONG, COLOR_SHORT),
                opacity=0.8,
            ),
            name="Daily Net PnL",
        ))
        apply_dark(fig_daily, "📊 Daily Net PnL (€)", height=280)
        st.plotly_chart(fig_daily, use_container_width=True)

        # ── Full performance table ────────────────────────────────────────────
        with st.expander("📋 Full Performance Scorecard"):
            rows = "".join(
                f"<tr><td>{k}</td><td style='text-align:right; color:{'#4ade80' if isinstance(v,(int,float)) and v >= 0 else '#f87171'};'><b>{v}</b></td></tr>"
                for k, v in bt_summary.items()
            )
            st.markdown(f"""
            <table class="scorecard">
              <thead><tr><th>Metric</th><th>Value</th></tr></thead>
              <tbody>{rows}</tbody>
            </table>
            """, unsafe_allow_html=True)

    else:
        st.warning("Run the pipeline first to generate trading signals. Click '🚀 Run Full Pipeline' in the sidebar.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — AI INSIGHTS
# ════════════════════════════════════════════════════════════════════════════════

with tab_insights:
    st.markdown('<div class="section-header">🤖 AI Market Intelligence</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">LLM-powered analysis of market patterns, forecast quality, and trading opportunities</div>',
        unsafe_allow_html=True
    )

    # ── Mode badge ────────────────────────────────────────────────────────────
    mode_label = "OpenAI GPT-4o" if (use_openai and st.session_state.get("openai_key")) else "Mock Intelligence Engine"
    st.markdown(f"""
    <div style='display:flex; align-items:center; gap:10px; margin-bottom:16px;'>
        <div style='width:8px; height:8px; background:#4ade80; border-radius:50%; animation: pulse 2s infinite;'></div>
        <span style='color:#64748b; font-size:13px;'>Active Engine: <span style='color:#4ade80; font-weight:600;'>{mode_label}</span></span>
    </div>
    """, unsafe_allow_html=True)

    # ── Quick stats strip ─────────────────────────────────────────────────────
    from src.llm_agent import build_data_summary, quick_eda_insight

    summary_data = build_data_summary(df)

    stat_cols = st.columns(4)
    quick_stats = [
        ("Peak Demand Hour",   f"{summary_data.get('peak_demand_hour', 'N/A')}:00",  "⏰"),
        ("Peak Price Hour",    f"{summary_data.get('peak_price_hour',  'N/A')}:00",  "💶"),
        ("Peak Demand Month",  summary_data.get('peak_demand_month',  'N/A'),        "📅"),
        ("Trough Month",       summary_data.get('trough_demand_month','N/A'),        "❄️"),
    ]
    for col_s, (label, val, icon) in zip(stat_cols, quick_stats):
        with col_s:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{icon} {label}</div>
                <div class="kpi-value" style='font-size:20px;'>{val}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Main insights ─────────────────────────────────────────────────────────
    with st.spinner("🤖 Generating AI insights…"):
        if regen_insights or "llm_insights" not in st.session_state:
            # Try to load from disk first, then generate
            cached_path = ROOT / "data" / "processed" / "llm_insights.md"
            if cached_path.exists() and not regen_insights:
                insights_text = cached_path.read_text(encoding="utf-8")
            else:
                insights_text = generate_insights(df, use_openai=use_openai)
                cached_path.write_text(insights_text, encoding="utf-8")
            st.session_state["llm_insights"] = insights_text
        else:
            insights_text = st.session_state["llm_insights"]

    st.markdown(f"""
    <div class="insight-box">
    {insights_text}
    </div>
    """, unsafe_allow_html=True)

    # ── Per-column quick insights ─────────────────────────────────────────────
    st.markdown('<div class="section-header">🔍 Column-Level Insights</div>', unsafe_allow_html=True)
    insight_cols = st.columns(2)
    eda_columns = ["demand", "wind", "price", "temperature"]
    for i, col_name in enumerate(eda_columns):
        if col_name in df.columns:
            with insight_cols[i % 2]:
                insight = quick_eda_insight(df, col_name)
                st.markdown(f"""
                <div class="insight-box" style='margin-bottom:12px;'>
                    {insight}
                </div>
                """, unsafe_allow_html=True)

    # ── Top correlations ──────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔗 Top Feature Correlations</div>', unsafe_allow_html=True)
    corr_data = summary_data.get("top_correlations", {})
    if corr_data:
        corr_rows = "".join(
            f"<tr><td><code>{pair}</code></td>"
            f"<td style='color:{'#63b3ed' if v > 0 else '#f87171'}'>{v:+.3f}</td>"
            f"<td>{'Positive' if v > 0 else 'Negative'} {'strong' if abs(v) > 0.5 else 'moderate' if abs(v) > 0.3 else 'weak'} correlation</td></tr>"
            for pair, v in corr_data.items()
        )
        st.markdown(f"""
        <table class="scorecard">
          <thead><tr><th>Feature Pair</th><th>r</th><th>Interpretation</th></tr></thead>
          <tbody>{corr_rows}</tbody>
        </table>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 6 — SCENARIO SIMULATOR
# ════════════════════════════════════════════════════════════════════════════════

with tab_simulator:
    st.markdown('<div class="section-header">🎮 What-If Market Scenario Simulator</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Dynamically simulate weather anomalies and output scalings, and observe how the XGBoost models predict changes in demand, wind generation, and spot prices.</div>', unsafe_allow_html=True)

    # 1. Sliders for Scenario parameters
    sim_col1, sim_col2 = st.columns(2)
    with sim_col1:
        temp_shift = st.slider("Temperature Anomaly (°C)", -10.0, 10.0, 0.0, step=0.5, 
                               help="Simulate extreme heatwaves or cold snaps relative to historical observations.")
    with sim_col2:
        wind_scale = st.slider("Wind Output Scaling (%)", 0, 200, 100, step=10,
                               help="Simulate high wind events (e.g. 150%) or complete wind stillness (e.g. 10%).")

    # 2. Re-calculate inputs and run predictions
    df_sim = df.copy()
    wind_multiplier = wind_scale / 100.0

    # Modify primary variables
    df_sim["temperature"] = df["temperature"] + temp_shift
    df_sim["wind"] = df["wind"] * wind_multiplier

    # Recalculate derived columns
    for c in df_sim.columns:
        if c.startswith("temperature_lag") or c.startswith("temperature_roll_mean"):
            df_sim[c] = df[c] + temp_shift
        elif c.startswith("wind_lag") or c.startswith("wind_roll_mean") or c.startswith("wind_roll_std"):
            df_sim[c] = df[c] * wind_multiplier

    if "temp_sq" in df_sim.columns:
        df_sim["temp_sq"] = df_sim["temperature"] ** 2
    if "hdh" in df_sim.columns:
        df_sim["hdh"] = np.maximum(15.0 - df_sim["temperature"], 0)
    if "cdh" in df_sim.columns:
        df_sim["cdh"] = np.maximum(df_sim["temperature"] - 15.0, 0)
    if "wind_temp_interact" in df_sim.columns:
        df_sim["wind_temp_interact"] = df_sim["wind"] * df_sim["temperature"].abs()
    if "renewable_penetration" in df_sim.columns:
        df_sim["renewable_penetration"] = (df_sim["wind"] / df_sim["demand"]).clip(0, 2)
    if "demand_wind_spread" in df_sim.columns:
        df_sim["demand_wind_spread"] = df_sim["demand"] - df_sim["wind"]

    # Run ML Registry
    registry = ModelRegistry()
    registry.load_models()

    if registry.demand_model and registry.demand_model.is_trained:
        df_sim["demand_pred_sim"] = registry.demand_model.predict(df_sim)
    else:
        df_sim["demand_pred_sim"] = df_sim["demand_pred"]

    if registry.wind_model and registry.wind_model.is_trained:
        df_sim["wind_pred_sim"] = registry.wind_model.predict(df_sim)
    else:
        df_sim["wind_pred_sim"] = df_sim["wind_pred"]

    # Clip negative predictions
    df_sim["demand_pred_sim"] = df_sim["demand_pred_sim"].clip(lower=0)
    df_sim["wind_pred_sim"] = df_sim["wind_pred_sim"].clip(lower=0)

    # Recalculate simulated spot price
    df_sim["price_sim"] = df["price"] + 0.012 * (df_sim["demand_pred_sim"] - df["demand_pred"]) - 0.03 * (df_sim["wind_pred_sim"] - df["wind_pred"])
    df_sim["price_sim"] = df_sim["price_sim"].clip(5.0, 200.0)

    # 3. KPI Display
    kpi_sim_col1, kpi_sim_col2, kpi_sim_col3 = st.columns(3)
    
    demand_delta = df_sim["demand_pred_sim"].mean() - df["demand_pred"].mean()
    wind_delta = df_sim["wind_pred_sim"].mean() - df["wind_pred"].mean()
    price_delta = df_sim["price_sim"].mean() - df["price"].mean()

    with kpi_sim_col1:
        color_d = "#4ade80" if demand_delta < 0 else "#f87171"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Simulated Avg Demand</div>
            <div class="kpi-value">{df_sim['demand_pred_sim'].mean():,.0f} MW</div>
            <div class="kpi-delta" style="color:{color_d};">{demand_delta:+.1f} MW ({demand_delta/df['demand_pred'].mean()*100:+.1f}%)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with kpi_sim_col2:
        color_w = "#4ade80" if wind_delta > 0 else "#f87171"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Simulated Avg Wind</div>
            <div class="kpi-value">{df_sim['wind_pred_sim'].mean():,.0f} MW</div>
            <div class="kpi-delta" style="color:{color_w};">{wind_delta:+.1f} MW ({wind_delta/df['wind_pred'].mean()*100:+.1f}%)</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_sim_col3:
        color_p = "#f87171" if price_delta > 0 else "#4ade80"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Simulated Avg Spot Price</div>
            <div class="kpi-value">€{df_sim['price_sim'].mean():.2f}/MWh</div>
            <div class="kpi-delta" style="color:{color_p};">€{price_delta:+.2f} ({price_delta/df['price'].mean()*100:+.1f}%)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 4. Comparative Charts (7-day view)
    sim_view_days = 7
    sim_cut = df_sim.index.max() - pd.Timedelta(days=sim_view_days)
    df_sim_fc = df_sim[df_sim.index >= sim_cut]
    df_orig_fc = df[df.index >= sim_cut]

    fig_d_sim = go.Figure()
    fig_d_sim.add_trace(go.Scatter(x=df_orig_fc.index, y=df_orig_fc["demand_pred"], name="Original Forecast", line=dict(color=COLOR_DEMAND, width=2)))
    fig_d_sim.add_trace(go.Scatter(x=df_sim_fc.index, y=df_sim_fc["demand_pred_sim"], name="Simulated Forecast", line=dict(color="#f6ad55", width=2, dash="dash")))
    apply_dark(fig_d_sim, "⚡ Demand Forecast Comparison (Original vs Simulated)", height=320)
    st.plotly_chart(fig_d_sim, use_container_width=True)

    fig_w_sim = go.Figure()
    fig_w_sim.add_trace(go.Scatter(x=df_orig_fc.index, y=df_orig_fc["wind_pred"], name="Original Forecast", line=dict(color=COLOR_WIND, width=2)))
    fig_w_sim.add_trace(go.Scatter(x=df_sim_fc.index, y=df_sim_fc["wind_pred_sim"], name="Simulated Forecast", line=dict(color="#a78bfa", width=2, dash="dash")))
    apply_dark(fig_w_sim, "💨 Wind Generation Comparison (Original vs Simulated)", height=320)
    st.plotly_chart(fig_w_sim, use_container_width=True)

    fig_p_sim = go.Figure()
    fig_p_sim.add_trace(go.Scatter(x=df_orig_fc.index, y=df_orig_fc["price"], name="Original Market Price", line=dict(color=COLOR_PRICE, width=2)))
    fig_p_sim.add_trace(go.Scatter(x=df_sim_fc.index, y=df_sim_fc["price_sim"], name="Simulated Market Price", line=dict(color="#f43f5e", width=2, dash="dash")))
    apply_dark(fig_p_sim, "💶 Electricity Spot Price Shift (Original vs Simulated)", height=320)
    st.plotly_chart(fig_p_sim, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# Footer
# ════════════════════════════════════════════════════════════════════════════════

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style='
    text-align: center;
    color: #334155;
    font-size: 12px;
    padding: 20px;
    border-top: 1px solid rgba(99,179,237,0.1);
    margin-top: 20px;
'>
    ⚡ <strong style='color:#475569;'>EnergyForge</strong> &nbsp;·&nbsp; 
    ML Forecasting & Trading Dashboard &nbsp;·&nbsp;
    Built with Python · XGBoost · Streamlit · Plotly &nbsp;·&nbsp;
    Portfolio Project — Energy Trading Analytics
</div>
""", unsafe_allow_html=True)
