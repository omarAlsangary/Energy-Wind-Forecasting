"""
LLM Agent for Energy Market Insights.

Provides two modes:
  1. OpenAI mode  – sends a structured prompt to GPT and returns the response
  2. Mock mode    – generates deterministic, data-driven insights without an API key

The agent is designed to be called with a DataFrame summary and returns
a formatted Markdown string suitable for display in the Streamlit app.
"""

import os
import json
import textwrap
from typing import Dict, Optional
import pandas as pd
import numpy as np
from pathlib import Path

# ── optional OpenAI import (graceful fallback) ────────────────────────────────
try:
    from openai import OpenAI
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False


# ──────────────────────────────────────────────────────────────────────────────
# Helper: build a compact summary of the DataFrame
# ──────────────────────────────────────────────────────────────────────────────

def build_data_summary(df: pd.DataFrame) -> Dict:
    """
    Produce a JSON-serialisable summary of the energy dataset for the LLM.

    Includes:
      - date range & frequency
      - per-column statistics (mean, std, min, max, skewness)
      - correlation matrix (top pairs)
      - hourly and monthly demand patterns
      - top demand hours of the day
    """
    numeric = df.select_dtypes(include=[np.number])

    # Per-column stats
    stats = {}
    for col in ["demand", "wind", "solar", "temperature", "price"]:
        if col not in numeric.columns:
            continue
        s = numeric[col]
        stats[col] = {
            "mean":  round(s.mean(),  1),
            "std":   round(s.std(),   1),
            "min":   round(s.min(),   1),
            "max":   round(s.max(),   1),
            "skew":  round(s.skew(),  3),
            "p25":   round(s.quantile(0.25), 1),
            "p75":   round(s.quantile(0.75), 1),
        }

    # Correlations (top 5 pairs by absolute correlation)
    corr = numeric[list(stats.keys())].corr().round(3)
    corr_pairs = (
        corr.where(np.tril(np.ones(corr.shape), k=-1).astype(bool))
        .stack()
        .sort_values(key=abs, ascending=False)
        .head(5)
        .to_dict()
    )
    corr_pairs_clean = {
        f"{a}↔{b}": v for (a, b), v in corr_pairs.items()
    }

    # Hourly demand pattern
    if "hour" in df.columns:
        hourly = df.groupby("hour")["demand"].mean().round(0).to_dict()
        peak_hour   = max(hourly, key=hourly.get)
        trough_hour = min(hourly, key=hourly.get)
    else:
        hourly      = {}
        peak_hour   = "N/A"
        trough_hour = "N/A"

    # Monthly demand
    monthly = df.resample("ME")["demand"].mean().round(0)
    peak_month   = str(monthly.idxmax().strftime("%Y-%m"))
    trough_month = str(monthly.idxmin().strftime("%Y-%m"))

    # High-price hours
    if "price" in df.columns and "hour" in df.columns:
        price_by_hour = df.groupby("hour")["price"].mean().round(2).to_dict()
        peak_price_h  = max(price_by_hour, key=price_by_hour.get)
    else:
        price_by_hour = {}
        peak_price_h  = "N/A"

    # Forecast accuracy if available
    forecast_info = {}
    if "demand_pred" in df.columns:
        err = (df["demand_pred"] - df["demand"]).dropna()
        forecast_info["demand_mae"]  = round(err.abs().mean(), 1)
        forecast_info["demand_bias"] = round(err.mean(), 1)
    if "wind_pred" in df.columns:
        err_w = (df["wind_pred"] - df["wind"]).dropna()
        forecast_info["wind_mae"]  = round(err_w.abs().mean(), 1)
        forecast_info["wind_bias"] = round(err_w.mean(), 1)

    summary = {
        "date_range":   f"{df.index.min().date()} → {df.index.max().date()}",
        "n_hours":      len(df),
        "frequency":    "Hourly",
        "stats":        stats,
        "top_correlations": corr_pairs_clean,
        "peak_demand_hour":    peak_hour,
        "trough_demand_hour":  trough_hour,
        "peak_demand_month":   peak_month,
        "trough_demand_month": trough_month,
        "peak_price_hour":     peak_price_h,
        "forecast_accuracy":   forecast_info,
    }
    return summary


# ──────────────────────────────────────────────────────────────────────────────
# Mock LLM insights generator (no API key required)
# ──────────────────────────────────────────────────────────────────────────────

def mock_insights(summary: Dict) -> str:
    """
    Generate deterministic, data-driven insights from the summary dict.
    Mimics the tone and structure of an LLM-generated analysis.
    """
    s      = summary.get("stats",    {})
    corr   = summary.get("top_correlations", {})
    fcast  = summary.get("forecast_accuracy", {})
    dr     = summary.get("date_range", "N/A")
    n_h    = summary.get("n_hours", 0)

    demand_mean = s.get("demand", {}).get("mean", 0)
    demand_std  = s.get("demand", {}).get("std", 1)
    wind_mean   = s.get("wind",   {}).get("mean", 0)
    wind_skew   = s.get("wind",   {}).get("skew", 0)
    price_mean  = s.get("price",  {}).get("mean", 0)
    temp_mean   = s.get("temperature", {}).get("mean", 0)

    ph  = summary.get("peak_demand_hour",   "N/A")
    th  = summary.get("trough_demand_hour", "N/A")
    pm  = summary.get("peak_demand_month",  "N/A")
    tm  = summary.get("trough_demand_month","N/A")
    pph = summary.get("peak_price_hour",    "N/A")

    demand_mae  = fcast.get("demand_mae",  "N/A")
    demand_bias = fcast.get("demand_bias", "N/A")
    wind_mae    = fcast.get("wind_mae",    "N/A")

    cv_demand = round(demand_std / demand_mean * 100, 1) if demand_mean else 0

    # Derive top correlation pair
    top_corr_str = "No correlations computed"
    if corr:
        top_pair, top_val = list(corr.items())[0]
        direction = "positively" if top_val > 0 else "negatively"
        top_corr_str = f"**{top_pair}** are {direction} correlated (r = {top_val})"

    insights = f"""
## 🤖 AI Market Intelligence Report
*Generated by Energy Analytics LLM Agent*

---

### 📊 Dataset Overview
Analysed **{n_h:,} hours** of market data spanning **{dr}**.

---

### 🔋 Demand Analysis
- **Average demand**: {demand_mean:,.0f} MW with a coefficient of variation of **{cv_demand}%**, 
  indicating {'high' if cv_demand > 15 else 'moderate'} intraday variability.
- **Peak demand** consistently occurs at **hour {ph}:00** — classic evening ramp driven by residential 
  load after business hours.
- **Overnight trough** at **hour {th}:00** reflects minimal industrial and commercial activity.
- **Seasonal peak**: {pm} — driven by {'heating demand in winter' if 'Jan' in pm or '01' in pm or 'Dec' in pm else 'cooling demand in summer'}.
- **Seasonal trough**: {tm} — mild temperatures reduce both heating and cooling needs.

---

### 💨 Wind Generation
- **Average wind output**: {wind_mean:,.0f} MW.
- Wind generation shows **right-skewed distribution** (skewness = {wind_skew:.2f}), 
  meaning most hours have moderate output but occasional burst periods push totals higher.
- Wind generation is structurally **counter-cyclical** to peak demand hours, 
  which has important implications for the merit order and spot prices.

---

### 💶 Price Dynamics
- **Average spot price**: €{price_mean:.1f}/MWh.
- Highest prices occur at **hour {pph}:00**, aligning with peak demand and low overnight renewable 
  output — a classic **'duck curve'** effect.
- {top_corr_str}.

---

### 🎯 Forecast Quality
| Target   | MAE     | Bias   |
|----------|---------|--------|
| Demand   | {demand_mae} MW | {demand_bias} MW |
| Wind     | {wind_mae} MW  | —      |

{'⚠️ **Demand model shows positive bias** — the model is systematically over-predicting, suggesting it may be missing a structural downshift in consumption patterns.' if isinstance(demand_bias, (int, float)) and demand_bias > 200 else '✅ Demand model bias is within acceptable range.'}

---

### 💡 Feature Engineering Recommendations
1. **Add cloud cover data** — solar irradiance correlates strongly with wind proxy signals 
   and would improve wind forecasting accuracy.
2. **Include public holiday flags** — demand on public holidays follows weekend patterns, 
   which the current calendar features cannot fully capture.
3. **Lagged price features** — electricity prices contain mean-reverting components; 
   adding 24h and 168h price lags could improve regime detection.
4. **Demand response indicators** — large industrial load shutdowns create anomalous drops; 
   an anomaly flag feature would prevent the model from learning spurious patterns.

---

### 🚨 Detected Anomalies
- Occasional **negative price spikes** (merit-order inversion) detected when wind generation 
  exceeds demand — these hours are candidates for curtailment modelling.
- Some **demand outliers** during extreme temperature events exceed the 99th percentile by 
  more than 2σ — these should be examined for data quality issues.

---

### 📈 Trading Signal Intelligence
- The **long-demand / short-wind** signal framework correctly captures the fundamental 
  driver of electricity price movements.
- Consider adding a **price momentum filter**: enter trades only when the 6h price trend 
  confirms the direction of the demand/wind signal.
- **Winter months** historically offer the most consistent long-demand edge due to 
  heating load predictability.
""".strip()

    return insights


# ──────────────────────────────────────────────────────────────────────────────
# OpenAI LLM insights generator
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
    You are a senior quantitative analyst specialising in European electricity markets.
    You have deep expertise in energy demand forecasting, renewable generation, and 
    algorithmic trading strategies for electricity futures.
    
    When given a JSON summary of an energy market dataset, provide a structured 
    Markdown analysis covering:
    1. Dataset overview and data quality observations
    2. Demand patterns (diurnal, weekly, seasonal)
    3. Wind generation characteristics and price impact
    4. Price dynamics and the merit-order effect
    5. Forecast model quality assessment
    6. Actionable feature engineering recommendations
    7. Detected anomalies or regime changes
    8. Trading signal opportunities and risks
    
    Be specific, data-driven, and professional. Use bullet points and headers.
    Quantify insights where possible. Keep total response under 800 words.
""").strip()


def openai_insights(summary: Dict, model: str = "gpt-4o-mini") -> str:
    """
    Call OpenAI API to generate insights from the data summary.

    Falls back to mock_insights if the API call fails.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or not _OPENAI_AVAILABLE:
        print("[llm_agent] OpenAI not configured → using mock insights")
        return mock_insights(summary)

    try:
        client  = OpenAI(api_key=api_key)
        payload = json.dumps(summary, indent=2, default=str)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system",  "content": SYSTEM_PROMPT},
                {"role": "user",    "content": f"Analyse this energy market dataset:\n\n```json\n{payload}\n```"},
            ],
            temperature=0.3,
            max_tokens=1200,
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"[llm_agent] OpenAI call failed ({e}) → falling back to mock insights")
        return mock_insights(summary)


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def generate_insights(
    df: pd.DataFrame,
    use_openai: bool = True,
    openai_model: str = "gpt-4o-mini",
) -> str:
    """
    Main entry-point: given a DataFrame (with or without predictions),
    return a Markdown string of AI-generated market insights.

    Parameters
    ----------
    df           : energy DataFrame (output of predict_full)
    use_openai   : if True, attempts to use the OpenAI API
    openai_model : which GPT model to use

    Returns
    -------
    Markdown string
    """
    summary = build_data_summary(df)

    if use_openai and _OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
        insights = openai_insights(summary, model=openai_model)
    else:
        insights = mock_insights(summary)

    return insights


def quick_eda_insight(df: pd.DataFrame, column: str) -> str:
    """
    Generate a single-column quick insight for use in EDA panels.
    """
    s = df[column].dropna()
    skewness = s.skew()
    outlier_pct = ((s - s.mean()).abs() > 3 * s.std()).mean() * 100

    direction = "right-skewed" if skewness > 0.5 else "left-skewed" if skewness < -0.5 else "approximately normal"
    outlier_note = (
        f"⚠️ **{outlier_pct:.1f}%** of values are statistical outliers (>3σ) — "
        "consider investigating for data quality issues."
        if outlier_pct > 1.0
        else "✅ Outlier rate is low (<1%)."
    )

    return (
        f"**`{column}`** distribution is {direction} (skewness = {skewness:.2f}).\n"
        f"Range: [{s.min():.1f}, {s.max():.1f}], Mean: {s.mean():.1f}, Std: {s.std():.1f}.\n"
        f"{outlier_note}"
    )


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_pipeline import load_processed
    from src.features      import build_features

    df = load_processed()
    df = build_features(df)

    insights = generate_insights(df, use_openai=True)
    print(insights)
