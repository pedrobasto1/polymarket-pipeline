"""
Model Evaluation — Backtesting, calibration analysis, and visualization.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("evaluation")


class ModelEvaluator:
    """
    Evaluate prediction models with:
      - Classification metrics (AUC, accuracy, F1, precision, recall)
      - Calibration analysis (predicted vs actual probabilities)
      - Profit simulation (simulated P&L from model-guided trading)
      - Feature importance ranking
    """

    @staticmethod
    def full_report(
        y_true: np.ndarray,
        y_proba: np.ndarray,
        threshold: float = 0.5,
    ) -> dict:
        """
        Generate a comprehensive evaluation report.

        Args:
          y_true  — True binary labels (0/1)
          y_proba — Predicted probabilities of class 1
          threshold — Classification threshold

        Returns dict with all metrics.
        """
        from sklearn.metrics import (
            accuracy_score,
            brier_score_loss,
            classification_report,
            f1_score,
            log_loss,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        y_pred = (y_proba >= threshold).astype(int)

        report = {
            "auc_roc": roc_auc_score(y_true, y_proba),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "brier_score": brier_score_loss(y_true, y_proba),
            "log_loss": log_loss(y_true, y_proba),
            "n_samples": len(y_true),
            "class_balance": y_true.mean(),
            "threshold": threshold,
        }

        logger.info("\n" + "=" * 50)
        logger.info("EVALUATION REPORT")
        logger.info("=" * 50)
        for k, v in report.items():
            if isinstance(v, float):
                logger.info(f"  {k:20s}: {v:.4f}")
            else:
                logger.info(f"  {k:20s}: {v}")

        return report

    @staticmethod
    def calibration_analysis(
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bins: int = 10,
    ) -> pd.DataFrame:
        """
        Analyze calibration: are predicted probabilities accurate?

        Bins predictions and compares mean predicted prob vs actual frequency.
        A well-calibrated model has these values close together.
        """
        bins = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(y_proba, bins) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)

        rows = []
        for i in range(n_bins):
            mask = bin_indices == i
            if mask.sum() == 0:
                continue
            rows.append({
                "bin_lower": bins[i],
                "bin_upper": bins[i + 1],
                "n_samples": mask.sum(),
                "mean_predicted": y_proba[mask].mean(),
                "actual_frequency": y_true[mask].mean(),
                "calibration_error": abs(y_proba[mask].mean() - y_true[mask].mean()),
            })

        cal_df = pd.DataFrame(rows)

        ece = (
            (cal_df["calibration_error"] * cal_df["n_samples"]).sum()
            / cal_df["n_samples"].sum()
        )
        logger.info(f"Expected Calibration Error (ECE): {ece:.4f}")

        return cal_df

    @staticmethod
    def profit_simulation(
        y_true: np.ndarray,
        y_proba: np.ndarray,
        market_prices: np.ndarray,
        stake: float = 10.0,
        edge_threshold: float = 0.05,
    ) -> dict:
        """
        Simulate P&L from model-guided trading.

        Strategy: Buy "Yes" when model_prob > market_price + edge_threshold.
                  Buy "No" when model_prob < market_price - edge_threshold.

        Args:
          y_true         — True outcomes (1=Yes won, 0=No won)
          y_proba        — Model's predicted P(Yes)
          market_prices  — Market's implied P(Yes) at time of "trade"
          stake          — USD per trade
          edge_threshold — Minimum edge required to trade

        Returns dict with P&L statistics.
        """
        total_pnl = 0
        trades = 0
        wins = 0

        for i in range(len(y_true)):
            model_p = y_proba[i]
            market_p = market_prices[i]
            edge = model_p - market_p

            if abs(edge) < edge_threshold:
                continue  # No trade — insufficient edge

            trades += 1

            if edge > 0:
                # Buy Yes at market_price
                cost = stake * market_p
                payout = stake if y_true[i] == 1 else 0
            else:
                # Buy No at (1 - market_price)
                cost = stake * (1 - market_p)
                payout = stake if y_true[i] == 0 else 0

            pnl = payout - cost
            total_pnl += pnl
            if pnl > 0:
                wins += 1

        result = {
            "total_trades": trades,
            "total_pnl": total_pnl,
            "avg_pnl_per_trade": total_pnl / trades if trades > 0 else 0,
            "win_rate": wins / trades if trades > 0 else 0,
            "roi_pct": (total_pnl / (stake * trades) * 100) if trades > 0 else 0,
        }

        logger.info("\n" + "=" * 50)
        logger.info("PROFIT SIMULATION")
        logger.info("=" * 50)
        for k, v in result.items():
            logger.info(f"  {k:25s}: {v:.2f}")

        return result

    @staticmethod
    def save_report(
        report: dict,
        calibration: pd.DataFrame,
        feature_importance: pd.DataFrame,
        output_dir: Path,
    ):
        """Save evaluation artifacts."""
        output_dir.mkdir(parents=True, exist_ok=True)

        pd.Series(report).to_csv(output_dir / "metrics.csv")
        calibration.to_csv(output_dir / "calibration.csv", index=False)
        feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)
        logger.info(f"Evaluation saved to {output_dir}")
