"""
Historical Data Pipeline — Full end-to-end data collection and export.

Orchestrates:
  1. Gamma API → Events + Markets (active + resolved)
  2. CLOB API  → Price histories for all tokens
  3. CLOB API  → Orderbook snapshots for active markets
  4. Data API  → Trade histories per market
  5. Data API  → Leaderboard snapshots
  6. Export    → Parquet files for analysis
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config.settings import storage_config
from src.data.collector import DataCollector
from src.data.storage import SQLiteStore, export_to_parquet
from src.utils.logger import get_logger

logger = get_logger("pipeline.historical")


def run_historical_pipeline(
    output_dir: Path | None = None,
    include_resolved: bool = True,
    price_limit: int | None = None,
    orderbook_limit: int | None = 300,
    trades_limit: int | None = 300,
    export_parquet: bool = True,
) -> dict:
    """
    Run the full historical data collection pipeline.

    Steps:
      1. Collect all events and markets from Gamma API
      2. Collect full price histories from CLOB API
      3. Collect orderbook snapshots from CLOB API
      4. Collect trade histories from Data API
      5. Collect leaderboard from Data API
      6. Export everything to Parquet

    Args:
      output_dir       — Directory for Parquet exports
      include_resolved — Include closed/resolved markets
      price_limit      — Max tokens for price history (None = all)
      orderbook_limit  — Max tokens for orderbook snapshots
      trades_limit     — Max markets for trade collection
      export_parquet   — Whether to export Parquet files

    Returns:
      Summary dict with collection counts and export paths.
    """
    out = output_dir or storage_config.PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)

    store = SQLiteStore()
    collector = DataCollector(store=store)

    try:
        # Run full collection
        summary = collector.collect_all(
            include_resolved=include_resolved,
            price_history_limit=price_limit,
            orderbook_limit=orderbook_limit,
            trades_limit=trades_limit,
        )
    finally:
        # Close only the API clients, NOT the store
        collector.gamma.close()
        collector.clob.close()
        collector.data.close()

    # Export to Parquet
    if export_parquet:
        logger.info("Exporting to Parquet...")
        exports = {}

        markets_df = store.get_all_markets_df()
        if not markets_df.empty:
            exports["markets"] = str(export_to_parquet(markets_df, "markets", out))

        resolved_df = store.get_resolved_markets_df()
        if not resolved_df.empty:
            exports["resolved_markets"] = str(
                export_to_parquet(resolved_df, "resolved_markets", out)
            )

        # Price history can be tens of millions of rows — export in chunks
        # to avoid loading everything into RAM at once
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            price_path = out / "price_history.parquet"
            chunk_size = 500_000
            writer = None
            total_price_rows = 0

            for chunk_df in pd.read_sql(
                "SELECT * FROM price_history ORDER BY token_id, timestamp",
                store.conn,
                chunksize=chunk_size,
            ):
                table = pa.Table.from_pandas(chunk_df, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(str(price_path), table.schema)
                writer.write_table(table)
                total_price_rows += len(chunk_df)
                logger.info(f"  Price export: {total_price_rows:,} rows written...")

            if writer:
                writer.close()
                exports["price_history"] = str(price_path)
                logger.info(f"Exported {total_price_rows:,} price rows to {price_path}")
            else:
                logger.info("No price history data to export")

        except Exception as e:
            logger.warning(f"Price history Parquet export failed: {e}")
            logger.warning("Data is safe in SQLite — query it directly.")

        trades_df = store.get_trades_df()
        if not trades_df.empty:
            exports["trades"] = str(export_to_parquet(trades_df, "trades", out))

        leaderboard_df = store.get_leaderboard_df()
        if not leaderboard_df.empty:
            exports["leaderboard"] = str(
                export_to_parquet(leaderboard_df, "leaderboard", out)
            )

        summary["exports"] = exports

    store.close()
    return summary


def run_incremental_update(
    price_interval: str = "1d",
    orderbook_limit: int | None = 200,
    trades_limit: int | None = 200,
) -> dict:
    """
    Run an incremental data update (new events + recent price data).

    Use this for daily/periodic refreshes instead of a full re-collect.
    """
    logger.info("Running incremental update...")

    store = SQLiteStore()

    with DataCollector(store=store) as collector:
        # Only fetch active events (new + updated)
        markets = collector.collect_events_and_markets(
            include_resolved=False,
        )

        # Get recent price data (last 24h)
        prices = collector.collect_price_histories(interval=price_interval)

        # Refresh orderbooks
        orderbooks = collector.collect_orderbook_snapshots(limit=orderbook_limit)

        # Recent trades
        trades = collector.collect_market_trades(limit_markets=trades_limit)

    store.close()

    return {
        "markets": markets,
        "price_points": prices,
        "orderbooks": orderbooks,
        "trades": trades,
    }
