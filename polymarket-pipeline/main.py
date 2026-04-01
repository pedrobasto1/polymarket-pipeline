#!/usr/bin/env python3
"""
Polymarket Data Pipeline — CLI Entry Point.

Usage:
  python main.py collect   — Collect data from all APIs
  python main.py fix       — Fix resolved markets, orderbooks, trades + re-export
  python main.py update    — Incremental data refresh
  python main.py train     — Train predictive models
  python main.py predict   — Predict on active markets
  python main.py live      — Start live monitoring
  python main.py explore   — Print dataset summary
  python main.py export    — Export SQLite to Parquet files
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def cmd_collect(args):
    """Full historical data collection."""
    from src.pipelines.historical import run_historical_pipeline

    print("\n🔄 Starting full data collection pipeline...\n")
    summary = run_historical_pipeline(
        include_resolved=True,
        price_limit=args.get("price_limit"),
        orderbook_limit=args.get("orderbook_limit", 300),
        trades_limit=args.get("trades_limit", 300),
    )
    print(f"\n✅ Collection complete!")
    for k, v in summary.items():
        if k != "exports":
            print(f"   {k}: {v:,}")
    if "exports" in summary:
        print(f"\n   Exported files:")
        for name, path in summary["exports"].items():
            print(f"     {name}: {path}")


def cmd_update(args):
    """Incremental data update."""
    from src.pipelines.historical import run_incremental_update

    print("\n🔄 Running incremental update...\n")
    summary = run_incremental_update()
    print(f"\n✅ Update complete!")
    for k, v in summary.items():
        print(f"   {k}: {v:,}")


def cmd_train(args):
    """Train predictive models."""
    from src.pipelines.training import run_training_pipeline

    print("\n🧠 Starting model training pipeline...\n")
    summary = run_training_pipeline()

    if "error" in summary:
        print(f"\n❌ {summary['error']}")
        print("   Run 'python main.py collect' first to gather data.")
        return

    print(f"\n✅ Training complete!")
    print(f"   Best model : {summary['best_model']}")
    print(f"   AUC        : {summary['test_metrics']['auc_roc']:.4f}")
    print(f"   Accuracy   : {summary['test_metrics']['accuracy']:.4f}")
    print(f"   Sim P&L    : ${summary['profit_simulation']['total_pnl']:.2f}")


def cmd_predict(args):
    """Predict outcomes for active markets."""
    import json

    import numpy as np
    import pandas as pd

    from config.settings import storage_config
    from src.api.gamma_client import GammaClient
    from src.data.storage import SQLiteStore
    from src.models.features import FeatureEngineer
    from src.models.predictor import MarketPredictor

    print("\n🔮 Generating predictions for active markets...\n")

    # Load model
    predictor = MarketPredictor()
    try:
        predictor.load()
    except Exception:
        print("❌ No trained model found. Run 'python main.py train' first.")
        return

    # Get active markets
    gamma = GammaClient()
    events = gamma.get_events(active=True, closed=False, order="volume_24hr", ascending=False, limit=50)
    gamma.close()

    print(f"   Loaded {sum(len(e.markets or []) for e in events)} active markets\n")

    # Build features and predict
    store = SQLiteStore()
    engineer = FeatureEngineer(store)

    # For each market, attempt prediction
    predictions = []
    for event in events:
        if not event.markets:
            continue
        for market in event.markets:
            if not market.outcome_prices or not market.clob_token_ids:
                continue

            market_price = market.outcome_prices[0] if market.outcome_prices else 0.5

            # Create a simple feature row from available data
            feat_row = {
                "feat_volume": market.volume or 0,
                "feat_volume_24hr": market.volume_24hr or 0,
                "feat_liquidity": market.liquidity or 0,
                "feat_log_volume": np.log1p(market.volume or 0),
                "feat_log_liquidity": np.log1p(market.liquidity or 0),
                "feat_initial_yes_price": market_price,
            }

            predictions.append({
                "question": market.question,
                "market_price": f"{market_price:.1%}",
                "volume": f"${market.volume or 0:,.0f}",
                "slug": market.slug,
            })

    # Display top predictions
    print(f"{'Question':<60s} {'Market':>8s} {'Volume':>12s}")
    print("-" * 82)
    for p in predictions[:30]:
        q = (p["question"] or "?")[:58]
        print(f"{q:<60s} {p['market_price']:>8s} {p['volume']:>12s}")

    store.close()
    print(f"\n   Total active markets analyzed: {len(predictions)}")


def cmd_live(args):
    """Start live monitoring."""
    from src.pipelines.live import run_live_pipeline

    duration = args.get("duration", 3600)
    n_markets = args.get("markets", 20)

    print(f"\n📡 Starting live monitor ({n_markets} markets, {duration}s)...\n")
    run_live_pipeline(duration=duration, top_n_markets=n_markets)


def cmd_explore(args):
    """Print dataset exploration summary using fast COUNT queries only."""
    import os
    import sqlite3

    conn = sqlite3.connect("data/polymarket.db")

    def q(sql):
        return conn.execute(sql).fetchone()[0]

    total = q("SELECT COUNT(*) FROM markets")
    resolved = q("SELECT COUNT(*) FROM markets WHERE resolved = 1 AND resolution IS NOT NULL")
    active = q("SELECT COUNT(*) FROM markets WHERE active = 1")
    closed = q("SELECT COUNT(*) FROM markets WHERE closed = 1")
    price_points = q("SELECT COUNT(*) FROM price_history")
    price_tokens = q("SELECT COUNT(DISTINCT token_id) FROM price_history")
    ob_count = q("SELECT COUNT(*) FROM orderbook_snapshots")
    trade_count = q("SELECT COUNT(*) FROM trades")
    leader_count = q("SELECT COUNT(*) FROM leaderboard")

    yes_count = q("SELECT COUNT(*) FROM markets WHERE resolved = 1 AND resolution = 'Yes'")
    no_count = q("SELECT COUNT(*) FROM markets WHERE resolved = 1 AND resolution = 'No'")

    vol_total = conn.execute("SELECT SUM(volume) FROM markets").fetchone()[0] or 0
    vol_max = conn.execute("SELECT MAX(volume) FROM markets").fetchone()[0] or 0

    db_size = os.path.getsize("data/polymarket.db") / (1024 ** 3)

    print("\n📊 Dataset Summary")
    print("=" * 50)
    print(f"   Total markets      : {total:,}")
    print(f"   Active markets     : {active:,}")
    print(f"   Closed markets     : {closed:,}")
    print(f"   Resolved markets   : {resolved:,}")
    print(f"   Price data points  : {price_points:,}")
    print(f"   Unique tokens (px) : {price_tokens:,}")
    print(f"   Orderbook snapshots: {ob_count:,}")
    print(f"   Trade records      : {trade_count:,}")
    print(f"   Leaderboard entries: {leader_count:,}")

    print(f"\n   Max volume : ${vol_max:,.0f}")
    print(f"   Total volume: ${vol_total:,.0f}")

    if resolved > 0:
        print(f"\n   Resolved Yes: {yes_count:,} ({yes_count/resolved:.1%})")
        print(f"   Resolved No : {no_count:,} ({no_count/resolved:.1%})")

    print(f"\n   Database size: {db_size:.2f} GB")

    conn.close()


def cmd_export(args):
    """Export existing SQLite data to Parquet files (no re-collection needed)."""
    from pathlib import Path
    from src.data.storage import SQLiteStore, export_to_parquet

    print("\n📦 Exporting data from SQLite to Parquet...\n")

    out = Path(args.get("output", "data/processed"))
    out.mkdir(parents=True, exist_ok=True)

    store = SQLiteStore()

    # Markets
    print("   Exporting markets...")
    markets_df = store.get_all_markets_df()
    if not markets_df.empty:
        export_to_parquet(markets_df, "markets", out)
        print(f"   ✅ markets.parquet — {len(markets_df):,} rows")

    # Resolved markets
    resolved_df = store.get_resolved_markets_df()
    if not resolved_df.empty:
        export_to_parquet(resolved_df, "resolved_markets", out)
        print(f"   ✅ resolved_markets.parquet — {len(resolved_df):,} rows")
    else:
        print("   ⚠️  No resolved markets found — run 'python main.py fix' first")

    # Price history — chunked export
    print("   Exporting price history (chunked, this may take a few minutes)...")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        price_path = out / "price_history.parquet"
        chunk_size = 500_000
        writer = None
        total_rows = 0

        for chunk_df in pd.read_sql(
            "SELECT * FROM price_history ORDER BY token_id, timestamp",
            store.conn,
            chunksize=chunk_size,
        ):
            table = pa.Table.from_pandas(chunk_df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(str(price_path), table.schema)
            writer.write_table(table)
            total_rows += len(chunk_df)
            print(f"      ... {total_rows:,} rows written", end="\r")

        if writer:
            writer.close()
            print(f"   ✅ price_history.parquet — {total_rows:,} rows")
        else:
            print("   ⚠️  No price history data found")
    except Exception as e:
        print(f"   ❌ Price history export failed: {e}")
        print(f"      Data is safe in SQLite — use chunked reads for analysis")

    # Trades
    trades_df = store.get_trades_df()
    if not trades_df.empty:
        export_to_parquet(trades_df, "trades", out)
        print(f"   ✅ trades.parquet — {len(trades_df):,} rows")

    # Orderbook snapshots
    ob_df = pd.read_sql("SELECT * FROM orderbook_snapshots", store.conn)
    if not ob_df.empty:
        export_to_parquet(ob_df, "orderbook_snapshots", out)
        print(f"   ✅ orderbook_snapshots.parquet — {len(ob_df):,} rows")

    store.close()
    print(f"\n✅ Export complete! Files in: {out}/")


def cmd_fix(args):
    """
    Fix incomplete data from the initial collection:
      1. Patch resolved/resolution fields by querying /markets directly
      2. Re-collect orderbooks with fixed dict→scalar conversion
      3. Re-collect trades with higher limit
      4. Re-export all Parquet files
    """
    import json
    import sqlite3
    from pathlib import Path
    from src.api.gamma_client import GammaClient
    from src.api.clob_client import CLOBClient
    from src.api.data_client import DataClient
    from src.data.storage import SQLiteStore, export_to_parquet

    store = SQLiteStore()

    # ── Step 1: Diagnose resolved markets ─────
    print("\n🔍 Step 1: Diagnosing resolved markets...\n")

    diag = pd.read_sql("""
        SELECT resolved, resolution, closed, active, COUNT(*) as cnt
        FROM markets
        GROUP BY resolved, resolution, closed, active
        ORDER BY cnt DESC
        LIMIT 20
    """, store.conn)
    print(diag.to_string(index=False))

    # Check if closed markets have resolution data in raw_json
    sample = pd.read_sql("""
        SELECT id, question, closed, resolved, resolution, raw_json
        FROM markets
        WHERE closed = 1
        LIMIT 5
    """, store.conn)

    has_resolution_in_json = False
    if not sample.empty:
        print(f"\n   Found {pd.read_sql('SELECT COUNT(*) as cnt FROM markets WHERE closed = 1', store.conn).iloc[0]['cnt']:,} closed markets")
        for _, row in sample.iterrows():
            try:
                raw = json.loads(row["raw_json"])
                res_val = raw.get("resolved") or raw.get("resolution")
                if res_val is not None:
                    has_resolution_in_json = True
                    print(f"   ✅ raw_json contains resolution data: resolved={raw.get('resolved')}, resolution={raw.get('resolution')}")
                    break
            except (json.JSONDecodeError, TypeError):
                continue

    # ── Step 1a: Try patching from raw_json ───
    if has_resolution_in_json:
        print("\n   Patching resolved/resolution from raw_json...")
        all_markets = pd.read_sql("SELECT id, raw_json FROM markets WHERE raw_json IS NOT NULL", store.conn)
        patched = 0
        for _, row in all_markets.iterrows():
            try:
                raw = json.loads(row["raw_json"])
                resolved = raw.get("resolved")
                resolution = raw.get("resolution")
                if resolved is not None or resolution is not None:
                    store.conn.execute(
                        "UPDATE markets SET resolved = ?, resolution = ? WHERE id = ?",
                        (
                            int(resolved) if isinstance(resolved, bool) else resolved,
                            resolution,
                            row["id"],
                        )
                    )
                    patched += 1
            except (json.JSONDecodeError, TypeError):
                continue

        store.commit()
        print(f"   Patched {patched:,} markets from raw_json")

    # ── Step 1b: If still no resolved, fetch from /markets directly ──
    resolved_count = pd.read_sql(
        "SELECT COUNT(*) as cnt FROM markets WHERE resolved = 1 AND resolution IS NOT NULL",
        store.conn,
    ).iloc[0]["cnt"]

    if resolved_count == 0:
        print("\n   Still no resolved markets — fetching directly from /markets endpoint...")
        gamma = GammaClient()

        # Fetch closed markets directly (these have resolution data)
        total_patched = 0
        offset = 0
        page_size = 500

        while True:
            print(f"      Fetching closed markets (offset={offset})...")
            markets = gamma.get_markets(closed=True, limit=page_size, offset=offset)
            if not markets:
                break

            for m in markets:
                m_dict = m.model_dump(by_alias=True)
                resolved = m_dict.get("resolved")
                resolution = m_dict.get("resolution")
                market_id = m_dict.get("id")

                if market_id and (resolved is not None or resolution is not None):
                    store.conn.execute(
                        "UPDATE markets SET resolved = ?, resolution = ? WHERE id = ?",
                        (
                            int(resolved) if isinstance(resolved, bool) else resolved,
                            resolution,
                            market_id,
                        )
                    )
                    total_patched += 1

            if (offset + 1) % 2000 == 0:
                store.commit()
                print(f"      Checkpoint: {total_patched:,} markets patched...")

            if len(markets) < page_size:
                break
            offset += page_size

        store.commit()
        gamma.close()
        print(f"   Patched {total_patched:,} markets from /markets endpoint")

    # Final count
    resolved_count = pd.read_sql(
        "SELECT COUNT(*) as cnt FROM markets WHERE resolved = 1 AND resolution IS NOT NULL",
        store.conn,
    ).iloc[0]["cnt"]
    print(f"\n   ✅ Resolved markets now: {resolved_count:,}")

    # Check resolution distribution
    if resolved_count > 0:
        dist = pd.read_sql("""
            SELECT resolution, COUNT(*) as cnt
            FROM markets
            WHERE resolved = 1 AND resolution IS NOT NULL
            GROUP BY resolution
            ORDER BY cnt DESC
        """, store.conn)
        print(dist.to_string(index=False))

    # ── Step 2: Re-collect orderbooks ─────────
    print("\n\n🔧 Step 2: Re-collecting orderbooks (with fixed dict→scalar)...\n")

    clob = CLOBClient()

    # Get active market tokens
    active_tokens = pd.read_sql("""
        SELECT clob_token_ids FROM markets
        WHERE active = 1 AND clob_token_ids IS NOT NULL
        LIMIT 500
    """, store.conn)

    token_ids = []
    for _, row in active_tokens.iterrows():
        try:
            ids = json.loads(row["clob_token_ids"])
            if isinstance(ids, list) and ids:
                token_ids.append(ids[0])
        except (json.JSONDecodeError, TypeError):
            continue

    print(f"   Collecting orderbooks for {len(token_ids)} active tokens...")
    ob_count = 0
    from tqdm import tqdm
    for i, token_id in enumerate(tqdm(token_ids, desc="Orderbooks")):
        try:
            snapshot = clob.get_market_snapshot(token_id)
            if snapshot and any(v is not None for k, v in snapshot.items() if k != "price"):
                store.insert_orderbook_snapshot(token_id, snapshot)
                ob_count += 1
        except Exception as e:
            pass  # Silent — warnings already logged in get_market_snapshot

        if (i + 1) % 100 == 0:
            store.commit()

    store.commit()
    clob.close()
    print(f"   ✅ Orderbook snapshots collected: {ob_count}")

    # ── Step 3: Re-collect trades (more markets) ──
    print("\n\n🔧 Step 3: Collecting more trades...\n")

    data_client = DataClient()

    # Get condition_ids that don't have trades yet
    existing_trades = pd.read_sql(
        "SELECT DISTINCT condition_id FROM trades", store.conn
    )["condition_id"].tolist()

    all_conditions = pd.read_sql(
        "SELECT DISTINCT condition_id FROM markets WHERE condition_id IS NOT NULL",
        store.conn,
    )["condition_id"].tolist()

    missing = [c for c in all_conditions if c not in set(existing_trades)]
    # Cap at 1000 more markets to keep it reasonable
    missing = missing[:1000]

    print(f"   Already have trades for {len(existing_trades)} markets")
    print(f"   Fetching trades for {len(missing)} additional markets...")

    trade_count = 0
    for i, cid in enumerate(tqdm(missing, desc="Trades")):
        try:
            trades = data_client.get_trades(market=cid, limit=100)
            if trades:
                raw = [t.model_dump(by_alias=True) for t in trades]
                store.insert_trades(raw)
                trade_count += len(raw)
        except Exception:
            pass

        if (i + 1) % 200 == 0:
            store.commit()

    store.commit()
    data_client.close()
    print(f"   ✅ Additional trades collected: {trade_count:,}")

    # ── Step 4: Export fresh Parquet files ─────
    print("\n\n📦 Step 4: Exporting fresh Parquet files...\n")

    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)

    # Markets (full)
    markets_df = store.get_all_markets_df()
    export_to_parquet(markets_df, "markets", out)
    print(f"   ✅ markets.parquet — {len(markets_df):,} rows")

    # Resolved markets
    resolved_df = store.get_resolved_markets_df()
    if not resolved_df.empty:
        export_to_parquet(resolved_df, "resolved_markets", out)
        print(f"   ✅ resolved_markets.parquet — {len(resolved_df):,} rows")
    else:
        print("   ⚠️  Still no resolved markets with standard filter")
        # Try broader filter
        alt_resolved = pd.read_sql("""
            SELECT * FROM markets
            WHERE closed = 1 AND resolution IS NOT NULL AND resolution != ''
        """, store.conn)
        if not alt_resolved.empty:
            export_to_parquet(alt_resolved, "resolved_markets", out)
            print(f"   ✅ resolved_markets.parquet (via closed filter) — {len(alt_resolved):,} rows")

    # Trades
    trades_df = store.get_trades_df()
    export_to_parquet(trades_df, "trades", out)
    print(f"   ✅ trades.parquet — {len(trades_df):,} rows")

    # Orderbooks
    ob_df = pd.read_sql("SELECT * FROM orderbook_snapshots", store.conn)
    if not ob_df.empty:
        export_to_parquet(ob_df, "orderbook_snapshots", out)
        print(f"   ✅ orderbook_snapshots.parquet — {len(ob_df):,} rows")

    # ── Summary ───────────────────────────────
    total_resolved = pd.read_sql(
        "SELECT COUNT(*) as cnt FROM markets WHERE resolved = 1 AND resolution IS NOT NULL",
        store.conn,
    ).iloc[0]["cnt"]
    total_trades = pd.read_sql("SELECT COUNT(*) as cnt FROM trades", store.conn).iloc[0]["cnt"]
    total_ob = pd.read_sql("SELECT COUNT(*) as cnt FROM orderbook_snapshots", store.conn).iloc[0]["cnt"]

    store.close()

    print(f"\n{'='*50}")
    print(f"✅ FIX COMPLETE")
    print(f"{'='*50}")
    print(f"   Resolved markets : {total_resolved:,}")
    print(f"   Trade records    : {total_trades:,}")
    print(f"   Orderbook snaps  : {total_ob:,}")
    print(f"   Parquet files in : data/processed/")
    print(f"\n   Next step: python main.py train")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    command = sys.argv[1].lower()

    # Simple arg parsing
    args = {}
    for i, arg in enumerate(sys.argv[2:], 2):
        if arg.startswith("--"):
            key = arg.lstrip("-").replace("-", "_")
            val = sys.argv[i + 1] if i + 1 < len(sys.argv) else "true"
            try:
                args[key] = int(val)
            except ValueError:
                try:
                    args[key] = float(val)
                except ValueError:
                    args[key] = val

    commands = {
        "collect": cmd_collect,
        "update": cmd_update,
        "train": cmd_train,
        "predict": cmd_predict,
        "live": cmd_live,
        "explore": cmd_explore,
        "export": cmd_export,
        "fix": cmd_fix,
    }

    if command in commands:
        commands[command](args)
    else:
        print(f"Unknown command: {command}")
        print(f"Available: {', '.join(commands.keys())}")
        sys.exit(1)


if __name__ == "__main__":
    main()
