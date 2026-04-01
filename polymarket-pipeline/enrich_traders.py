#!/usr/bin/env python3
"""
Enrich trader profiles from existing trade + market data.
Pure local computation — no API calls, runs in ~2-5 minutes.

Creates a new 'trader_profiles' table with rich metrics per trader,
and exports to Parquet.

Usage:
    python enrich_traders.py
"""
import sqlite3
import time
import os

import pandas as pd

DB_PATH = "data/polymarket.db"


def main():
    print(f"\n{'='*60}")
    print(f"TRADER PROFILE ENRICHMENT")
    print(f"{'='*60}")
    print(f"  Database: {DB_PATH} ({os.path.getsize(DB_PATH) / (1024**3):.2f} GB)")

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")

    trade_count = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    trader_count = conn.execute("SELECT COUNT(DISTINCT proxy_wallet) FROM trades WHERE proxy_wallet IS NOT NULL").fetchone()[0]
    print(f"  Total trades : {trade_count:,}")
    print(f"  Unique traders: {trader_count:,}")
    print(f"{'='*60}\n")

    # ── Step 1: Create trader_profiles table ──
    print("  Step 1: Creating trader_profiles table...")
    start = time.time()

    conn.execute("DROP TABLE IF EXISTS trader_profiles")
    conn.execute("""
        CREATE TABLE trader_profiles (
            proxy_wallet TEXT PRIMARY KEY,
            total_trades INTEGER,
            total_volume REAL,
            avg_trade_size REAL,
            markets_traded INTEGER,
            unique_outcomes INTEGER,
            buy_count INTEGER,
            sell_count INTEGER,
            buy_ratio REAL,
            first_trade_ts INTEGER,
            last_trade_ts INTEGER,
            active_days INTEGER,
            avg_trades_per_day REAL,
            yes_trades INTEGER,
            no_trades INTEGER,
            yes_ratio REAL,
            avg_price_paid REAL,
            median_trade_size REAL,
            max_single_trade REAL,
            distinct_slugs INTEGER
        )
    """)

    # ── Step 2: Compute base metrics ──────────
    print("  Step 2: Computing base trader metrics...")

    conn.execute("""
        INSERT INTO trader_profiles
        SELECT
            proxy_wallet,
            COUNT(*) as total_trades,
            SUM(size * price) as total_volume,
            AVG(size) as avg_trade_size,
            COUNT(DISTINCT condition_id) as markets_traded,
            COUNT(DISTINCT outcome) as unique_outcomes,
            SUM(CASE WHEN side = 'BUY' THEN 1 ELSE 0 END) as buy_count,
            SUM(CASE WHEN side = 'SELL' THEN 1 ELSE 0 END) as sell_count,
            CAST(SUM(CASE WHEN side = 'BUY' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) as buy_ratio,
            MIN(timestamp) as first_trade_ts,
            MAX(timestamp) as last_trade_ts,
            CAST((MAX(timestamp) - MIN(timestamp)) / 86400.0 AS INTEGER) + 1 as active_days,
            CAST(COUNT(*) AS REAL) / (CAST((MAX(timestamp) - MIN(timestamp)) / 86400.0 AS INTEGER) + 1) as avg_trades_per_day,
            SUM(CASE WHEN outcome = 'Yes' THEN 1 ELSE 0 END) as yes_trades,
            SUM(CASE WHEN outcome = 'No' THEN 1 ELSE 0 END) as no_trades,
            CAST(SUM(CASE WHEN outcome = 'Yes' THEN 1 ELSE 0 END) AS REAL) / NULLIF(COUNT(*), 0) as yes_ratio,
            AVG(price) as avg_price_paid,
            0 as median_trade_size,
            MAX(size * price) as max_single_trade,
            COUNT(DISTINCT slug) as distinct_slugs
        FROM trades
        WHERE proxy_wallet IS NOT NULL
        GROUP BY proxy_wallet
    """)
    conn.commit()

    profiles_count = conn.execute("SELECT COUNT(*) FROM trader_profiles").fetchone()[0]
    print(f"  Built {profiles_count:,} trader profiles in {time.time()-start:.1f}s")

    # ── Step 3: Compute win rate ──────────────
    print("  Step 3: Computing win rates (trades vs market resolution)...")
    start = time.time()

    # Add win rate columns
    conn.execute("ALTER TABLE trader_profiles ADD COLUMN winning_trades INTEGER DEFAULT 0")
    conn.execute("ALTER TABLE trader_profiles ADD COLUMN losing_trades INTEGER DEFAULT 0")
    conn.execute("ALTER TABLE trader_profiles ADD COLUMN win_rate REAL DEFAULT 0")
    conn.execute("ALTER TABLE trader_profiles ADD COLUMN estimated_pnl REAL DEFAULT 0")

    # A winning trade: bought Yes and market resolved Yes, or bought No and resolved No
    conn.execute("""
        UPDATE trader_profiles SET winning_trades = (
            SELECT COUNT(*)
            FROM trades t
            JOIN markets m ON t.condition_id = m.condition_id
            WHERE t.proxy_wallet = trader_profiles.proxy_wallet
              AND m.resolved = 1
              AND m.resolution IS NOT NULL
              AND t.side = 'BUY'
              AND (
                  (t.outcome = 'Yes' AND m.resolution = 'Yes')
                  OR (t.outcome = 'No' AND m.resolution = 'No')
              )
        )
    """)

    conn.execute("""
        UPDATE trader_profiles SET losing_trades = (
            SELECT COUNT(*)
            FROM trades t
            JOIN markets m ON t.condition_id = m.condition_id
            WHERE t.proxy_wallet = trader_profiles.proxy_wallet
              AND m.resolved = 1
              AND m.resolution IS NOT NULL
              AND t.side = 'BUY'
              AND (
                  (t.outcome = 'Yes' AND m.resolution = 'No')
                  OR (t.outcome = 'No' AND m.resolution = 'Yes')
              )
        )
    """)

    conn.execute("""
        UPDATE trader_profiles
        SET win_rate = CAST(winning_trades AS REAL) / NULLIF(winning_trades + losing_trades, 0)
    """)

    # Estimated P&L: winning trades pay $1 per token, minus what was paid
    # Losing trades lose what was paid
    conn.execute("""
        UPDATE trader_profiles SET estimated_pnl = (
            SELECT COALESCE(SUM(
                CASE
                    WHEN (t.outcome = 'Yes' AND m.resolution = 'Yes')
                      OR (t.outcome = 'No' AND m.resolution = 'No')
                    THEN t.size * (1.0 - t.price)
                    ELSE -t.size * t.price
                END
            ), 0)
            FROM trades t
            JOIN markets m ON t.condition_id = m.condition_id
            WHERE t.proxy_wallet = trader_profiles.proxy_wallet
              AND m.resolved = 1
              AND m.resolution IS NOT NULL
              AND t.side = 'BUY'
        )
    """)

    conn.commit()
    print(f"  Win rates computed in {time.time()-start:.1f}s")

    # ── Step 4: Add trader tier classification ──
    print("  Step 4: Classifying trader tiers...")

    conn.execute("ALTER TABLE trader_profiles ADD COLUMN tier TEXT DEFAULT 'casual'")

    # Whale: top 1% by volume
    conn.execute("""
        UPDATE trader_profiles SET tier = 'whale'
        WHERE total_volume >= (
            SELECT total_volume FROM trader_profiles
            ORDER BY total_volume DESC
            LIMIT 1 OFFSET (SELECT COUNT(*) / 100 FROM trader_profiles)
        )
    """)

    # Active: 50+ trades and 10+ markets
    conn.execute("""
        UPDATE trader_profiles SET tier = 'active'
        WHERE tier = 'casual' AND total_trades >= 50 AND markets_traded >= 10
    """)

    # Smart money: high win rate + meaningful sample
    conn.execute("""
        UPDATE trader_profiles SET tier = 'smart_money'
        WHERE (winning_trades + losing_trades) >= 20 AND win_rate >= 0.6
    """)

    conn.commit()

    # ── Step 5: Update leaderboard with real P&L ──
    print("  Step 5: Rebuilding leaderboard with real P&L...")

    conn.execute("DELETE FROM leaderboard")
    conn.execute("""
        INSERT INTO leaderboard (address, rank, profit, volume, markets_traded, name, pseudonym, window, fetched_at)
        SELECT
            proxy_wallet,
            ROW_NUMBER() OVER (ORDER BY estimated_pnl DESC),
            estimated_pnl,
            total_volume,
            markets_traded,
            NULL,
            tier,
            'all',
            datetime('now')
        FROM trader_profiles
        WHERE (winning_trades + losing_trades) >= 5
        ORDER BY estimated_pnl DESC
        LIMIT 2000
    """)
    conn.commit()

    # ── Step 6: Print summary stats ───────────
    print(f"\n{'='*60}")
    print(f"TRADER PROFILE SUMMARY")
    print(f"{'='*60}")

    stats = conn.execute("""
        SELECT
            COUNT(*) as total_traders,
            SUM(CASE WHEN tier = 'whale' THEN 1 ELSE 0 END) as whales,
            SUM(CASE WHEN tier = 'smart_money' THEN 1 ELSE 0 END) as smart_money,
            SUM(CASE WHEN tier = 'active' THEN 1 ELSE 0 END) as active,
            SUM(CASE WHEN tier = 'casual' THEN 1 ELSE 0 END) as casual,
            AVG(win_rate) as avg_win_rate,
            MAX(estimated_pnl) as top_pnl,
            MIN(estimated_pnl) as worst_pnl,
            AVG(total_trades) as avg_trades,
            AVG(markets_traded) as avg_markets
        FROM trader_profiles
        WHERE (winning_trades + losing_trades) >= 1
    """).fetchone()

    print(f"  Total traders      : {stats[0]:,}")
    print(f"  Whales (top 1% vol): {stats[1]:,}")
    print(f"  Smart money (60%+) : {stats[2]:,}")
    print(f"  Active traders     : {stats[3]:,}")
    print(f"  Casual traders     : {stats[4]:,}")
    print(f"  Avg win rate       : {stats[5]:.1%}" if stats[5] else "  Avg win rate       : N/A")
    print(f"  Top trader P&L     : ${stats[6]:,.0f}" if stats[6] else "  Top trader P&L     : N/A")
    print(f"  Worst trader P&L   : ${stats[7]:,.0f}" if stats[7] else "  Worst trader P&L   : N/A")
    print(f"  Avg trades/trader  : {stats[8]:.0f}" if stats[8] else "  Avg trades/trader  : N/A")
    print(f"  Avg markets/trader : {stats[9]:.0f}" if stats[9] else "  Avg markets/trader : N/A")

    # Top 10 traders
    print(f"\n  Top 10 traders by estimated P&L:")
    top10 = conn.execute("""
        SELECT proxy_wallet, estimated_pnl, win_rate, total_trades, markets_traded, tier, total_volume
        FROM trader_profiles
        WHERE (winning_trades + losing_trades) >= 5
        ORDER BY estimated_pnl DESC
        LIMIT 10
    """).fetchall()

    print(f"  {'Wallet':<15s} {'P&L':>12s} {'Win%':>7s} {'Trades':>8s} {'Markets':>9s} {'Volume':>14s} {'Tier'}")
    print(f"  {'-'*14} {'-'*12} {'-'*7} {'-'*8} {'-'*9} {'-'*14} {'-'*10}")
    for row in top10:
        wallet = row[0][:12] + "..." if row[0] else "?"
        print(f"  {wallet:<15s} ${row[1]:>11,.0f} {row[2]:>6.1%} {row[3]:>8,} {row[4]:>9,} ${row[6]:>13,.0f} {row[5]}")

    # ── Step 7: Export everything ─────────────
    print(f"\n  Exporting Parquet files...")

    out = "data/processed"
    os.makedirs(out, exist_ok=True)

    df = pd.read_sql("SELECT * FROM trader_profiles", conn)
    df.to_parquet(f"{out}/trader_profiles.parquet", index=False)
    print(f"  trader_profiles.parquet: {len(df):,} rows")

    df = pd.read_sql("SELECT * FROM leaderboard", conn)
    df.to_parquet(f"{out}/leaderboard.parquet", index=False)
    print(f"  leaderboard.parquet: {len(df):,} rows")

    leader_count = conn.execute("SELECT COUNT(*) FROM leaderboard").fetchone()[0]
    profile_count = conn.execute("SELECT COUNT(*) FROM trader_profiles").fetchone()[0]

    conn.close()

    print(f"\n{'='*60}")
    print(f"COMPLETE")
    print(f"  Trader profiles    : {profile_count:,}")
    print(f"  Leaderboard entries: {leader_count:,}")
    print(f"  Files in           : {out}/")
    print(f"{'='*60}")
    print(f"\n  Data collection phase is DONE.")
    print(f"  Next step: build the Direction C model!")


if __name__ == "__main__":
    main()
