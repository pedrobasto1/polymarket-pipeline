"""
Feature Engineering — Transform raw Polymarket data into ML-ready features.

Produces a rich feature matrix from markets, price histories, orderbooks,
and trading data for predicting market outcomes.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.data.storage import SQLiteStore
from src.utils.logger import get_logger

logger = get_logger("features")


class FeatureEngineer:
    """
    Builds ML-ready feature matrices from collected Polymarket data.

    Feature categories:
      1. Market metadata features (from Gamma)
      2. Price dynamics features (from CLOB price history)
      3. Orderbook/liquidity features (from CLOB snapshots)
      4. Trading activity features (from Data API trades)
      5. Temporal features (time-based patterns)
    """

    def __init__(self, store: SQLiteStore):
        self.store = store

    def build_dataset(self) -> pd.DataFrame:
        """
        Build the complete feature matrix from all data sources.

        Target variable: 'resolved_yes' (1 if resolved "Yes", 0 if "No")
        Only includes resolved markets with sufficient data.
        """
        logger.info("Building feature dataset...")

        # Start with resolved markets
        markets_df = self.store.get_resolved_markets_df()
        if markets_df.empty:
            logger.warning("No resolved markets found")
            return pd.DataFrame()

        logger.info(f"Starting with {len(markets_df)} resolved markets")

        # Build target variable
        markets_df["resolved_yes"] = (
            markets_df["resolution"].str.strip().str.lower() == "yes"
        ).astype(int)

        # Add features
        df = markets_df.copy()
        df = self._add_metadata_features(df)
        df = self._add_price_features(df)
        df = self._add_orderbook_features(df)
        df = self._add_trade_features(df)
        df = self._add_temporal_features(df)

        # Clean up
        df = df.replace([np.inf, -np.inf], np.nan)

        feature_cols = [c for c in df.columns if c.startswith("feat_")]
        logger.info(f"Final dataset: {len(df)} rows, {len(feature_cols)} features")
        return df

    # ── 1. Market Metadata Features ───────────

    def _add_metadata_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features from market metadata (Gamma API data)."""
        logger.info("  Adding metadata features...")

        # Volume and liquidity
        df["feat_volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
        df["feat_volume_24hr"] = pd.to_numeric(df["volume_24hr"], errors="coerce").fillna(0)
        df["feat_liquidity"] = pd.to_numeric(df["liquidity"], errors="coerce").fillna(0)
        df["feat_log_volume"] = np.log1p(df["feat_volume"])
        df["feat_log_liquidity"] = np.log1p(df["feat_liquidity"])

        # Volume/liquidity ratio
        df["feat_vol_liq_ratio"] = (
            df["feat_volume"] / df["feat_liquidity"].replace(0, np.nan)
        ).fillna(0)

        # Initial implied probability (from outcome_prices at collection time)
        def extract_yes_price(row):
            try:
                prices = json.loads(row["outcome_prices"])
                return float(prices[0]) if prices else np.nan
            except (json.JSONDecodeError, TypeError, IndexError):
                return np.nan

        df["feat_initial_yes_price"] = df.apply(extract_yes_price, axis=1)
        df["feat_initial_no_price"] = 1.0 - df["feat_initial_yes_price"]

        # Negative risk indicator
        df["feat_neg_risk"] = pd.to_numeric(df["neg_risk"], errors="coerce").fillna(0)

        # Tick size
        df["feat_tick_size"] = pd.to_numeric(df["tick_size"], errors="coerce").fillna(0.01)

        return df

    # ── 2. Price Dynamics Features ────────────

    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features from CLOB price history timeseries."""
        logger.info("  Adding price dynamics features...")

        price_df = self.store.get_price_history_df()

        # Map token_ids to condition_ids via the markets table
        markets_all = self.store.get_all_markets_df()
        token_to_condition = {}
        for _, row in markets_all.iterrows():
            try:
                tokens = json.loads(row["clob_token_ids"])
                if tokens and row["condition_id"]:
                    token_to_condition[tokens[0]] = row["condition_id"]
            except (json.JSONDecodeError, TypeError):
                continue

        price_df["condition_id"] = price_df["token_id"].map(token_to_condition)
        price_df = price_df.dropna(subset=["condition_id"])

        if price_df.empty:
            logger.warning("  No price history matched to markets")
            for col in self._price_feature_names():
                df[col] = np.nan
            return df

        # Compute features per condition_id
        price_features = {}
        for cid, group in price_df.groupby("condition_id"):
            group = group.sort_values("timestamp")
            prices = group["price"].values

            feats = {}
            feats["feat_price_mean"] = np.mean(prices)
            feats["feat_price_std"] = np.std(prices) if len(prices) > 1 else 0
            feats["feat_price_min"] = np.min(prices)
            feats["feat_price_max"] = np.max(prices)
            feats["feat_price_range"] = feats["feat_price_max"] - feats["feat_price_min"]
            feats["feat_price_last"] = prices[-1] if len(prices) > 0 else np.nan
            feats["feat_price_first"] = prices[0] if len(prices) > 0 else np.nan

            # Trend: price change from first to last
            if len(prices) >= 2:
                feats["feat_price_trend"] = prices[-1] - prices[0]
                feats["feat_price_pct_change"] = (prices[-1] - prices[0]) / max(prices[0], 0.001)
            else:
                feats["feat_price_trend"] = 0
                feats["feat_price_pct_change"] = 0

            # Volatility (rolling std)
            if len(prices) >= 5:
                returns = np.diff(prices) / np.maximum(prices[:-1], 0.001)
                feats["feat_price_volatility"] = np.std(returns)
                feats["feat_price_skewness"] = float(pd.Series(returns).skew())
                feats["feat_price_kurtosis"] = float(pd.Series(returns).kurtosis())
            else:
                feats["feat_price_volatility"] = 0
                feats["feat_price_skewness"] = 0
                feats["feat_price_kurtosis"] = 0

            # Momentum indicators
            if len(prices) >= 10:
                # Moving average crossover signal
                ma_short = np.mean(prices[-5:])
                ma_long = np.mean(prices[-10:])
                feats["feat_ma_crossover"] = ma_short - ma_long
            else:
                feats["feat_ma_crossover"] = 0

            # Number of data points (proxy for market age/activity)
            feats["feat_price_datapoints"] = len(prices)

            # Time span covered
            timestamps = group["timestamp"].values
            if len(timestamps) >= 2:
                feats["feat_price_timespan_hours"] = (
                    (timestamps[-1] - timestamps[0]) / 3600
                )
            else:
                feats["feat_price_timespan_hours"] = 0

            price_features[cid] = feats

        # Merge into main dataframe
        price_feat_df = pd.DataFrame.from_dict(price_features, orient="index")
        price_feat_df.index.name = "condition_id"
        price_feat_df = price_feat_df.reset_index()

        df = df.merge(price_feat_df, on="condition_id", how="left")
        return df

    def _price_feature_names(self) -> list[str]:
        return [
            "feat_price_mean", "feat_price_std", "feat_price_min",
            "feat_price_max", "feat_price_range", "feat_price_last",
            "feat_price_first", "feat_price_trend", "feat_price_pct_change",
            "feat_price_volatility", "feat_price_skewness",
            "feat_price_kurtosis", "feat_ma_crossover",
            "feat_price_datapoints", "feat_price_timespan_hours",
        ]

    # ── 3. Orderbook Features ─────────────────

    def _add_orderbook_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features from CLOB orderbook snapshots."""
        logger.info("  Adding orderbook features...")

        # Map token_ids to condition_ids
        markets_all = self.store.get_all_markets_df()
        token_to_condition = {}
        for _, row in markets_all.iterrows():
            try:
                tokens = json.loads(row["clob_token_ids"])
                if tokens and row["condition_id"]:
                    token_to_condition[tokens[0]] = row["condition_id"]
            except (json.JSONDecodeError, TypeError):
                continue

        ob_df = pd.read_sql("SELECT * FROM orderbook_snapshots", self.store.conn)
        if ob_df.empty:
            for col in ["feat_ob_spread", "feat_ob_midpoint", "feat_ob_bid_depth",
                        "feat_ob_ask_depth", "feat_ob_depth_imbalance", "feat_ob_levels"]:
                df[col] = np.nan
            return df

        ob_df["condition_id"] = ob_df["token_id"].map(token_to_condition)
        ob_df = ob_df.dropna(subset=["condition_id"])

        # Aggregate (use latest snapshot per market)
        ob_features = {}
        for cid, group in ob_df.groupby("condition_id"):
            latest = group.iloc[-1]
            feats = {}
            feats["feat_ob_spread"] = latest.get("spread", np.nan)
            feats["feat_ob_midpoint"] = latest.get("midpoint", np.nan)
            feats["feat_ob_bid_depth"] = latest.get("bid_depth", np.nan)
            feats["feat_ob_ask_depth"] = latest.get("ask_depth", np.nan)

            bid = feats["feat_ob_bid_depth"] or 0
            ask = feats["feat_ob_ask_depth"] or 0
            total = bid + ask
            feats["feat_ob_depth_imbalance"] = (
                (bid - ask) / total if total > 0 else 0
            )
            feats["feat_ob_levels"] = (
                (latest.get("bid_levels", 0) or 0) + (latest.get("ask_levels", 0) or 0)
            )
            ob_features[cid] = feats

        ob_feat_df = pd.DataFrame.from_dict(ob_features, orient="index")
        ob_feat_df.index.name = "condition_id"
        ob_feat_df = ob_feat_df.reset_index()

        df = df.merge(ob_feat_df, on="condition_id", how="left")
        return df

    # ── 4. Trading Activity Features ──────────

    def _add_trade_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features from Data API trade history."""
        logger.info("  Adding trading activity features...")

        trades_df = self.store.get_trades_df()
        if trades_df.empty:
            for col in ["feat_trade_count", "feat_trade_volume", "feat_avg_trade_size",
                        "feat_buy_ratio", "feat_unique_traders", "feat_trade_frequency"]:
                df[col] = np.nan
            return df

        trade_features = {}
        for cid, group in trades_df.groupby("condition_id"):
            feats = {}
            feats["feat_trade_count"] = len(group)
            feats["feat_trade_volume"] = group["size"].sum()
            feats["feat_avg_trade_size"] = group["size"].mean()

            buys = (group["side"] == "BUY").sum()
            feats["feat_buy_ratio"] = buys / len(group) if len(group) > 0 else 0.5
            feats["feat_unique_traders"] = group["proxy_wallet"].nunique()

            # Trade frequency (trades per hour)
            ts = group["timestamp"].dropna()
            if len(ts) >= 2:
                span_hours = (ts.max() - ts.min()) / 3600
                feats["feat_trade_frequency"] = (
                    len(group) / span_hours if span_hours > 0 else 0
                )
            else:
                feats["feat_trade_frequency"] = 0

            trade_features[cid] = feats

        trade_feat_df = pd.DataFrame.from_dict(trade_features, orient="index")
        trade_feat_df.index.name = "condition_id"
        trade_feat_df = trade_feat_df.reset_index()

        df = df.merge(trade_feat_df, on="condition_id", how="left")
        return df

    # ── 5. Temporal Features ──────────────────

    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Time-based features."""
        logger.info("  Adding temporal features...")

        def safe_parse(dt_str):
            if not dt_str or pd.isna(dt_str):
                return pd.NaT
            try:
                return pd.to_datetime(dt_str)
            except Exception:
                return pd.NaT

        df["_created"] = df["created_at"].apply(safe_parse)
        df["_end"] = df["end_date"].apply(safe_parse)

        # Market duration in days
        df["feat_duration_days"] = (
            (df["_end"] - df["_created"]).dt.total_seconds() / 86400
        )

        # Day of week created
        df["feat_created_dow"] = df["_created"].dt.dayofweek
        df["feat_created_hour"] = df["_created"].dt.hour

        # Month
        df["feat_created_month"] = df["_created"].dt.month

        # Is weekend
        df["feat_is_weekend"] = (df["feat_created_dow"] >= 5).astype(int)

        # Clean up temp columns
        df = df.drop(columns=["_created", "_end"], errors="ignore")
        return df

    def get_feature_columns(self, df: pd.DataFrame) -> list[str]:
        """Return just the feature columns (starting with 'feat_')."""
        return sorted([c for c in df.columns if c.startswith("feat_")])
