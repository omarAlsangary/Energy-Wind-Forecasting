# ⚡ Energy Demand & Wind Forecasting + Trading Simulation

A **production-quality portfolio project** demonstrating end-to-end ML engineering for electricity market forecasting and quantitative trading — built for energy trading roles (Cobblestone Energy style).

---

## 🏗️ Project Structure

```
energy_project/
├── app.py                    # Streamlit web dashboard (5 tabs)
├── main.py                   # End-to-end pipeline runner
├── requirements.txt
│
├── data/
│   ├── raw/                  # Raw synthetic data (auto-generated)
│   ├── processed/            # Cleaned data + model predictions
│   └── models/               # Saved XGBoost models + metrics
│
├── src/
│   ├── data_pipeline.py      # Synthetic data generation + preprocessing
│   ├── features.py           # Feature engineering (lags, rolling, cyclic)
│   ├── model.py              # XGBoost + Baseline models
│   ├── backtest.py           # Trading strategy + backtest engine
│   └── llm_agent.py          # AI insights (OpenAI / mock)
│
└── notebooks/
    ├── eda_seaborn.ipynb     # Seaborn EDA
    └── time_series_analysis.ipynb  # Time-series deep dive
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
cd energy_project
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python main.py
```
This will:
- Generate 2 years of synthetic hourly energy data
- Engineer 50+ time-series features
- Train XGBoost models for demand and wind forecasting
- Run the trading backtest simulation
- Generate LLM-powered market insights

### 3. Launch the dashboard
```bash
streamlit run app.py
```

### 4. (Optional) Use OpenAI for real insights
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

---

## 📊 Features

### Data Pipeline
- **Synthetic generation**: 2 years of realistic hourly data (demand, wind, solar, temperature, price)
- **Realistic physics**: merit-order price formation, heating/cooling demand, wind bursts
- **Preprocessing**: deduplication, gap-filling, winsorization

### Feature Engineering
- **Lag features**: 1h, 2h, 3h, 6h, 12h, 24h, 48h, 168h (1-week)
- **Rolling statistics**: 3h, 6h, 24h, 48h mean and std
- **Cyclic encodings**: sin/cos for hour, day-of-week, month, day-of-year
- **Weather interactions**: HDH, CDH, temperature², wind×temperature
- **Domain features**: renewable penetration, demand–wind spread

### ML Models
| Model | Target | MAPE |
|-------|--------|------|
| XGBoost | Demand | ~3–5% |
| XGBoost | Wind | ~8–12% |
| Baseline (24h lag) | Demand | ~8–12% |

### Trading Strategy
- **Long signal**: demand_pred > 60th percentile → long electricity
- **Short signal**: wind_pred > 65th percentile → short electricity
- **Risk controls**: stop-loss, transaction costs, position sizing
- **Metrics**: Sharpe, Sortino, Calmar, max drawdown, win rate, profit factor

### Dashboard (5 Tabs)
1. **Overview** — KPI cards, demand heatmap, model performance
2. **Forecast** — Actual vs predicted charts, scatter, feature importance
3. **EDA** — Correlation matrix, distributions, seasonality, price formation
4. **Trading** — Cumulative PnL, drawdown, monthly heatmap, performance scorecard
5. **AI Insights** — LLM-generated market intelligence

---

## 🤖 LLM Agent

The agent works in two modes:
- **OpenAI mode**: requires `OPENAI_API_KEY` in `.env` → uses GPT-4o-mini
- **Mock mode**: deterministic, data-driven insights (no API key needed)

---

## 📐 Tech Stack

| Category | Technology |
|----------|-----------|
| Core | Python 3.10+ |
| Data | Pandas, NumPy |
| ML | XGBoost, Scikit-learn |
| Visualisation | Plotly, Seaborn, Matplotlib |
| Dashboard | Streamlit |
| AI | OpenAI API (optional) |
| Notebooks | Jupyter |

---

## 💡 Interview Talking Points

1. **Time-series feature leakage prevention**: all lag/rolling features use `.shift(1)` to avoid lookahead
2. **Temporal train/test split**: respects time ordering (no shuffling)
3. **Merit-order price model**: renewable surplus suppresses spot prices — captured in `renewable_penetration` feature
4. **Stop-loss mechanism**: realistic risk management in the backtest
5. **XGBoost vs baseline**: quantified improvement showing ML adds value

---

*Built as a portfolio project for quantitative energy trading roles.*
