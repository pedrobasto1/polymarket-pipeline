"""
Predictive Models — Train and evaluate market outcome prediction models.

Supports XGBoost, LightGBM, and Logistic Regression with cross-validation,
hyperparameter tuning, and feature importance analysis.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from config.settings import model_config, storage_config
from src.utils.logger import get_logger

logger = get_logger("predictor")


class MarketPredictor:
    """
    Trains and evaluates predictive models for Polymarket outcomes.

    Models:
      - XGBoost (gradient boosted trees)
      - LightGBM (gradient boosted trees, faster)
      - Logistic Regression (baseline)

    The target is binary: did the market resolve to "Yes" (1) or "No" (0)?
    Model outputs are calibrated probabilities.
    """

    def __init__(self):
        self.models: dict[str, Any] = {}
        self.scaler = StandardScaler()
        self.feature_cols: list[str] = []
        self.is_fitted = False

    def prepare_data(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "resolved_yes",
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Prepare feature matrix and target vector.

        Handles NaN imputation and scaling.
        """
        self.feature_cols = feature_cols

        X = df[feature_cols].copy()
        y = df[target_col].values

        # Drop rows with missing target
        valid_mask = ~np.isnan(y)
        X = X.loc[valid_mask]
        y = y[valid_mask]

        # Impute NaN features with median
        X = X.fillna(X.median())
        X = X.replace([np.inf, -np.inf], 0)

        logger.info(f"Data prepared: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Class balance: Yes={y.sum():.0f} ({y.mean():.1%}), No={len(y)-y.sum():.0f}")

        return X.values, y, feature_cols

    def train_all(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
    ) -> dict[str, dict]:
        """
        Train all model types and return cross-validated metrics.

        Returns dict of {model_name: {"cv_scores": [...], "mean_auc": float}}
        """
        from sklearn.metrics import (
            accuracy_score,
            brier_score_loss,
            log_loss,
            roc_auc_score,
        )

        results = {}

        # 1. XGBoost
        logger.info("Training XGBoost...")
        try:
            import xgboost as xgb

            xgb_model = xgb.XGBClassifier(
                max_depth=model_config.XGB_MAX_DEPTH,
                learning_rate=model_config.XGB_LEARNING_RATE,
                n_estimators=model_config.XGB_N_ESTIMATORS,
                min_child_weight=model_config.XGB_MIN_CHILD_WEIGHT,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=model_config.RANDOM_STATE,
                use_label_encoder=False,
                verbosity=0,
            )
            results["xgboost"] = self._cross_validate(xgb_model, X, y, "xgboost")
            self.models["xgboost"] = xgb_model
        except ImportError:
            logger.warning("XGBoost not installed, skipping")

        # 2. LightGBM
        logger.info("Training LightGBM...")
        try:
            import lightgbm as lgb

            lgb_model = lgb.LGBMClassifier(
                num_leaves=model_config.LGB_NUM_LEAVES,
                learning_rate=model_config.LGB_LEARNING_RATE,
                n_estimators=model_config.LGB_N_ESTIMATORS,
                objective="binary",
                random_state=model_config.RANDOM_STATE,
                verbose=-1,
            )
            results["lightgbm"] = self._cross_validate(lgb_model, X, y, "lightgbm")
            self.models["lightgbm"] = lgb_model
        except ImportError:
            logger.warning("LightGBM not installed, skipping")

        # 3. Logistic Regression (baseline)
        logger.info("Training Logistic Regression...")
        X_scaled = self.scaler.fit_transform(X)
        lr_model = LogisticRegression(
            max_iter=1000,
            random_state=model_config.RANDOM_STATE,
            C=1.0,
        )
        results["logistic"] = self._cross_validate(
            lr_model, X_scaled, y, "logistic"
        )
        self.models["logistic"] = lr_model

        # Fit all models on full data
        for name, model in self.models.items():
            data = X_scaled if name == "logistic" else X
            model.fit(data, y)

        self.is_fitted = True

        # Print comparison
        logger.info("\n" + "=" * 60)
        logger.info("MODEL COMPARISON (Cross-Validated)")
        logger.info("=" * 60)
        for name, metrics in results.items():
            logger.info(
                f"  {name:15s} | AUC: {metrics['mean_auc']:.4f} "
                f"| Accuracy: {metrics['mean_accuracy']:.4f} "
                f"| Brier: {metrics['mean_brier']:.4f}"
            )

        return results

    def _cross_validate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        name: str,
    ) -> dict:
        """Run stratified K-fold cross-validation."""
        from sklearn.metrics import (
            accuracy_score,
            brier_score_loss,
            roc_auc_score,
        )

        cv = StratifiedKFold(
            n_splits=model_config.CV_FOLDS,
            shuffle=True,
            random_state=model_config.RANDOM_STATE,
        )

        aucs, accs, briers = [], [], []

        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model.fit(X_train, y_train)
            y_proba = model.predict_proba(X_val)[:, 1]
            y_pred = (y_proba >= 0.5).astype(int)

            auc = roc_auc_score(y_val, y_proba)
            acc = accuracy_score(y_val, y_pred)
            brier = brier_score_loss(y_val, y_proba)

            aucs.append(auc)
            accs.append(acc)
            briers.append(brier)

        return {
            "cv_aucs": aucs,
            "cv_accuracies": accs,
            "cv_briers": briers,
            "mean_auc": np.mean(aucs),
            "mean_accuracy": np.mean(accs),
            "mean_brier": np.mean(briers),
            "std_auc": np.std(aucs),
        }

    def predict(self, X: np.ndarray, model_name: str = "xgboost") -> np.ndarray:
        """
        Predict outcome probabilities for new markets.

        Returns array of P(Yes) probabilities.
        """
        if not self.is_fitted:
            raise RuntimeError("Models not trained yet. Call train_all() first.")

        model = self.models.get(model_name)
        if model is None:
            raise ValueError(f"Model '{model_name}' not available")

        if model_name == "logistic":
            X = self.scaler.transform(X)

        return model.predict_proba(X)[:, 1]

    def get_feature_importance(
        self, model_name: str = "xgboost", top_n: int = 20
    ) -> pd.DataFrame:
        """
        Get feature importance from tree-based models.

        Returns DataFrame with feature names and importance scores.
        """
        model = self.models.get(model_name)
        if model is None:
            raise ValueError(f"Model '{model_name}' not available")

        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_
        elif hasattr(model, "coef_"):
            importance = np.abs(model.coef_[0])
        else:
            raise ValueError(f"Model '{model_name}' has no feature importance")

        imp_df = pd.DataFrame({
            "feature": self.feature_cols,
            "importance": importance,
        }).sort_values("importance", ascending=False)

        return imp_df.head(top_n)

    def save(self, path: Path | None = None):
        """Save trained models and scaler to disk."""
        storage_config.ensure_dirs()
        save_dir = path or storage_config.MODELS_DIR

        for name, model in self.models.items():
            model_path = save_dir / f"{name}_model.pkl"
            joblib.dump(model, model_path)
            logger.info(f"Saved {name} to {model_path}")

        joblib.dump(self.scaler, save_dir / "scaler.pkl")
        joblib.dump(self.feature_cols, save_dir / "feature_cols.pkl")

    def load(self, path: Path | None = None):
        """Load trained models from disk."""
        load_dir = path or storage_config.MODELS_DIR

        for pkl in load_dir.glob("*_model.pkl"):
            name = pkl.stem.replace("_model", "")
            self.models[name] = joblib.load(pkl)
            logger.info(f"Loaded {name} from {pkl}")

        scaler_path = load_dir / "scaler.pkl"
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)

        cols_path = load_dir / "feature_cols.pkl"
        if cols_path.exists():
            self.feature_cols = joblib.load(cols_path)

        self.is_fitted = len(self.models) > 0
