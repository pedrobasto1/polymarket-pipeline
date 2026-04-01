"""
Training Pipeline — End-to-end model training from collected data.

Steps:
  1. Load data from SQLite/Parquet
  2. Engineer features
  3. Train models (XGBoost, LightGBM, Logistic)
  4. Evaluate with cross-validation
  5. Run calibration analysis
  6. Simulate trading P&L
  7. Save models and reports
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import model_config, storage_config
from src.data.storage import SQLiteStore, export_to_parquet
from src.models.evaluation import ModelEvaluator
from src.models.features import FeatureEngineer
from src.models.predictor import MarketPredictor
from src.utils.logger import get_logger

logger = get_logger("pipeline.training")


def run_training_pipeline(
    db_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict:
    """
    Run the full training pipeline.

    Args:
      db_path    — Path to SQLite database (default: config)
      output_dir — Directory for model and report outputs

    Returns:
      Summary dict with metrics and paths.
    """
    out = output_dir or storage_config.MODELS_DIR
    out.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load Data ─────────────────────
    logger.info("Step 1: Loading data...")
    store = SQLiteStore(db_path)

    # ── Step 2: Feature Engineering ───────────
    logger.info("Step 2: Engineering features...")
    engineer = FeatureEngineer(store)
    dataset = engineer.build_dataset()

    if dataset.empty:
        logger.error("No data available for training. Run collection first.")
        store.close()
        return {"error": "No data"}

    feature_cols = engineer.get_feature_columns(dataset)
    logger.info(f"Features: {len(feature_cols)}")

    # Export the feature dataset
    export_to_parquet(dataset, "training_dataset", out)

    # ── Step 3: Prepare Data ──────────────────
    logger.info("Step 3: Preparing data...")
    predictor = MarketPredictor()
    X, y, feat_names = predictor.prepare_data(dataset, feature_cols)

    if len(X) < 50:
        logger.warning(f"Only {len(X)} samples — results may be unreliable")

    # ── Step 4: Train Models ──────────────────
    logger.info("Step 4: Training models...")
    cv_results = predictor.train_all(X, y, feat_names)

    # ── Step 5: Evaluate Best Model ───────────
    logger.info("Step 5: Evaluating...")

    # Select best model by AUC
    best_name = max(cv_results, key=lambda k: cv_results[k]["mean_auc"])
    logger.info(f"Best model: {best_name} (AUC={cv_results[best_name]['mean_auc']:.4f})")

    y_proba = predictor.predict(X, model_name=best_name)

    # Full evaluation report
    report = ModelEvaluator.full_report(y, y_proba)

    # Calibration analysis
    calibration = ModelEvaluator.calibration_analysis(y, y_proba)

    # Feature importance
    importance = predictor.get_feature_importance(model_name=best_name)
    logger.info("\nTop features:")
    for _, row in importance.head(10).iterrows():
        logger.info(f"  {row['feature']:35s} {row['importance']:.4f}")

    # ── Step 6: Profit Simulation ─────────────
    logger.info("Step 6: Simulating trading P&L...")

    # Use the last known price as market price for simulation
    market_prices = dataset.loc[
        dataset.index[:len(y_proba)], "feat_initial_yes_price"
    ].fillna(0.5).values[:len(y_proba)]

    profit_sim = ModelEvaluator.profit_simulation(
        y, y_proba, market_prices,
        stake=10.0, edge_threshold=0.05,
    )

    # ── Step 7: Save Everything ───────────────
    logger.info("Step 7: Saving models and reports...")
    predictor.save(out)

    ModelEvaluator.save_report(
        report, calibration, importance,
        output_dir=out / "evaluation",
    )

    summary = {
        "best_model": best_name,
        "n_samples": len(X),
        "n_features": len(feat_names),
        "cv_results": {
            k: {"auc": v["mean_auc"], "accuracy": v["mean_accuracy"]}
            for k, v in cv_results.items()
        },
        "test_metrics": report,
        "profit_simulation": profit_sim,
        "output_dir": str(out),
    }

    logger.info("\n" + "=" * 60)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Best model : {best_name}")
    logger.info(f"  AUC        : {report['auc_roc']:.4f}")
    logger.info(f"  Accuracy   : {report['accuracy']:.4f}")
    logger.info(f"  Brier Score: {report['brier_score']:.4f}")
    logger.info(f"  Sim P&L    : ${profit_sim['total_pnl']:.2f}")
    logger.info(f"  Sim ROI    : {profit_sim['roi_pct']:.1f}%")

    store.close()
    return summary
