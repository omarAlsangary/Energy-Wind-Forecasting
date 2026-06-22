"""
main.py — End-to-end pipeline runner.

Executes the full pipeline in order:
  1. Data generation & preprocessing  (data_pipeline)
  2. Feature engineering               (features)
  3. Model training                    (model)
  4. Full-dataset prediction           (model)
  5. Backtest                          (backtest)
  6. LLM insights                      (llm_agent)

Run with:
    python main.py                  # use cached data / models
    python main.py --force          # regenerate everything from scratch
    python main.py --no-openai      # skip OpenAI call, use mock insights
"""

import argparse
import sys
import time
from pathlib import Path

# ── make src importable when run from project root ────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from src.data_pipeline import run_pipeline, save_processed
from src.features      import build_features, get_feature_cols
from src.model         import ModelRegistry
from src.backtest      import run_backtest
from src.llm_agent     import generate_insights


# ──────────────────────────────────────────────────────────────────────────────
# Banner
# ──────────────────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║    ⚡  Energy Demand & Wind Forecasting + Trading Simulation  ⚡  ║
║         Production-ready ML Pipeline  |  Cobblestone Energy      ║
╚══════════════════════════════════════════════════════════════════╝
"""


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Energy Demand & Wind Forecasting Pipeline"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Regenerate synthetic data and retrain models from scratch"
    )
    parser.add_argument(
        "--no-openai", action="store_true",
        help="Skip OpenAI API call and use mock insights"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.15,
        help="Fraction of data reserved for testing (default: 0.15)"
    )
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline stages
# ──────────────────────────────────────────────────────────────────────────────

def _section(title: str) -> None:
    print(f"\n{'─' * 64}")
    print(f"  {title}")
    print(f"{'─' * 64}")


def main() -> None:
    print(BANNER)
    args = parse_args()
    t0   = time.time()

    # ── 1. Data ───────────────────────────────────────────────────────────────
    _section("STEP 1 / 6 — Data generation & preprocessing")
    df_processed = run_pipeline(force_regenerate=args.force)

    # ── 2. Feature engineering ────────────────────────────────────────────────
    _section("STEP 2 / 6 — Feature engineering")
    df_features = build_features(df_processed)

    demand_feats = get_feature_cols("demand")
    wind_feats   = get_feature_cols("wind")

    # Filter to only existing columns (safety net)
    demand_feats = [c for c in demand_feats if c in df_features.columns]
    wind_feats   = [c for c in wind_feats   if c in df_features.columns]

    print(f"  Demand feature count : {len(demand_feats)}")
    print(f"  Wind   feature count : {len(wind_feats)}")

    # ── 3. Model training ─────────────────────────────────────────────────────
    _section("STEP 3 / 6 — Model training (XGBoost + Baseline)")
    registry = ModelRegistry()

    if args.force:
        metrics = registry.train_all(
            df_features, demand_feats, wind_feats,
            test_size=args.test_size, save_models=True,
        )
    else:
        # Try to load pre-trained; retrain if missing
        registry.load_models()
        if not (registry.demand_model and registry.demand_model.is_trained):
            print("  No saved models found — training now …")
            metrics = registry.train_all(
                df_features, demand_feats, wind_feats,
                test_size=args.test_size, save_models=True,
            )
        else:
            print("  Pre-trained models loaded successfully.")
            metrics = {}

    # ── 4. Predictions ────────────────────────────────────────────────────────
    _section("STEP 4 / 6 — Generating predictions on full dataset")
    df_predictions = registry.predict_full(df_features)

    # Persist enriched dataset for the Streamlit app
    save_processed(df_predictions, "energy_predictions.csv")
    print("  Predictions saved → data/processed/energy_predictions.csv")

    # ── 5. Backtest ───────────────────────────────────────────────────────────
    _section("STEP 5 / 6 — Backtesting trading strategy")
    trade_df, summary, monthly_df = run_backtest(df_predictions)

    # Save backtest results
    bt_path = Path(__file__).parent / "data" / "processed" / "backtest_results.csv"
    trade_df.to_csv(bt_path)
    print(f"  Backtest results saved → {bt_path}")

    # ── 6. LLM Insights ───────────────────────────────────────────────────────
    _section("STEP 6 / 6 — Generating AI market insights")
    use_openai = not args.no_openai
    insights   = generate_insights(df_predictions, use_openai=use_openai)

    # Save insights for the app to pick up
    insights_path = Path(__file__).parent / "data" / "processed" / "llm_insights.md"
    insights_path.write_text(insights, encoding="utf-8")
    print(f"  Insights saved → {insights_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    _section(f"PIPELINE COMPLETE — {elapsed:.1f} s")
    print(f"  {'Dataset':30s} {len(df_processed):,} hours")
    print(f"  {'Feature columns':30s} {df_features.shape[1]}")

    if registry.metrics:
        print("\n  Model Performance:")
        print(f"  {'':4s}{'Model':<20} {'MAE':>8}  {'RMSE':>8}  {'MAPE%':>8}")
        print(f"  {'':4s}{'-'*50}")
        for target, m in registry.metrics.items():
            for model_name, met in m.items():
                print(
                    f"  {'':4s}{target+'-'+model_name:<20} "
                    f"{met['MAE']:>8.1f}  {met['RMSE']:>8.1f}  {met['MAPE_pct']:>7.2f}%"
                )

    print("\n  Trading Strategy Performance:")
    for k, v in summary.items():
        print(f"  {'':4s}{k:<30} {v}")

    print(
        "\n  ✅ Pipeline finished. Run the dashboard with:\n"
        "     streamlit run app.py\n"
    )


if __name__ == "__main__":
    main()
