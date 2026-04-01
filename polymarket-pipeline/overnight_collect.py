#!/usr/bin/env python3
"""
Overnight collection script — Trades + Leaderboard.

Collects trades for ALL resolved markets and attempts multiple
leaderboard endpoint variations.

Usage:
    python overnight_collect.py

Expected runtime: 8-12 hours for ~164k markets at ~4.5 req/s
Progress is saved every 500 markets — safe to interrupt and resume.
"""
import json
import os
import sqlite3
import time
import sys

import httpx

DB_PATH = "data/polymarket.db"
RATE_LIMIT_DELAY = 0.22  # ~4.5 req/s, safe under Polymarket's limits
COMMIT_EVERY = 500
TRADES_PER_MARKET = 100


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def collect_trades():
    """Collect trades for all resolved markets that don't have trades yet."""
    conn = get_connection()

    existing = set(
        r[0] for r in conn.execute(
            "SELECT DISTINCT condition_id FROM trades"
        ).fetchall()
    )

    print(f"\n{'='*60}")
    print(f"TRADE COLLECTION")
    print(f"{'='*60}")
    print(f"  Markets with trades already: {len(existing):,}")

    all_markets = conn.execute("""
        SELECT condition_id FROM markets
        WHERE resolved = 1
          AND condition_id IS NOT NULL
        ORDER BY volume DESC
    """).fetchall()

    todo = [r[0] for r in all_markets if r[0] not in existing]
    print(f"  Resolved markets total    : {len(all_markets):,}")
    print(f"  Still need trades         : {len(todo):,}")
    print(f"  Estimated time            : ~{len(todo) * RATE_LIMIT_DELAY / 3600:.1f} hours")
    print(f"  Saving checkpoint every   : {COMMIT_EVERY} markets")
    print(f"{'='*60}\n")

    client = httpx.Client(
        base_url="https://data-api.polymarket.com",
        timeout=httpx.Timeout(30.0, connect=10.0),
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=5, keepalive_expiry=60),
    )

    total_trades = 0
    errors = 0
    skipped = 0
    request_count = 0
    start_time = time.time()

    for i, cid in enumerate(todo):
        try:
            time.sleep(RATE_LIMIT_DELAY)
            request_count += 1

            # Recycle client every 5000 requests
            if request_count % 5000 == 0:
                client.close()
                time.sleep(2)
                client = httpx.Client(
                    base_url="https://data-api.polymarket.com",
                    timeout=httpx.Timeout(30.0, connect=10.0),
                    limits=httpx.Limits(max_connections=10, max_keepalive_connections=5, keepalive_expiry=60),
                )

            resp = client.get("/trades", params={"market": cid, "limit": TRADES_PER_MARKET})

            if resp.status_code == 200:
                trades = resp.json()
                if isinstance(trades, list) and trades:
                    for t in trades:
                        try:
                            conn.execute("""
                                INSERT OR IGNORE INTO trades
                                (proxy_wallet, condition_id, side, size, price, timestamp,
                                 title, slug, outcome, outcome_index, transaction_hash)
                                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                            """, (
                                t.get("proxyWallet"), t.get("conditionId"),
                                t.get("side"), t.get("size"), t.get("price"),
                                t.get("timestamp"), t.get("title"), t.get("slug"),
                                t.get("outcome"), t.get("outcomeIndex"),
                                t.get("transactionHash"),
                            ))
                        except Exception:
                            pass
                    total_trades += len(trades)
                else:
                    skipped += 1
            elif resp.status_code == 429:
                print(f"  Rate limited at market {i+1}, sleeping 30s...")
                time.sleep(30)
            else:
                errors += 1

        except (httpx.ConnectError, httpx.ReadTimeout, httpx.PoolTimeout):
            print(f"  Connection error at market {i+1}, recycling client...")
            try:
                client.close()
            except Exception:
                pass
            time.sleep(5)
            client = httpx.Client(
                base_url="https://data-api.polymarket.com",
                timeout=httpx.Timeout(30.0, connect=10.0),
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
            )
            errors += 1
        except KeyboardInterrupt:
            print(f"\n  Interrupted! Saving progress...")
            conn.commit()
            break
        except Exception:
            errors += 1

        if (i + 1) % COMMIT_EVERY == 0:
            conn.commit()
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            remaining = (len(todo) - i - 1) / rate if rate > 0 else 0
            print(
                f"  Checkpoint: {i+1:,}/{len(todo):,} markets | "
                f"{total_trades:,} trades | "
                f"{errors} errors | "
                f"~{remaining/3600:.1f}h remaining"
            )

    conn.commit()
    client.close()

    final_count = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    conn.close()

    print(f"\n{'='*60}")
    print(f"TRADES COMPLETE")
    print(f"  New trades collected : {total_trades:,}")
    print(f"  Markets with no data : {skipped:,}")
    print(f"  Errors               : {errors}")
    print(f"  Total trades in DB   : {final_count:,}")
    print(f"{'='*60}")

    return total_trades


def collect_leaderboard():
    """Try multiple leaderboard endpoint variations."""
    conn = get_connection()

    print(f"\n{'='*60}")
    print(f"LEADERBOARD COLLECTION")
    print(f"{'='*60}")

    client = httpx.Client(timeout=30.0)

    endpoints = [
        ("https://data-api.polymarket.com/leaderboard", {"window": "all", "limit": 100}),
        ("https://data-api.polymarket.com/leaderboard", {"limit": 100}),
        ("https://data-api.polymarket.com/leaders", {"limit": 100}),
        ("https://data-api.polymarket.com/rankings", {"limit": 100}),
        ("https://data-api.polymarket.com/profit-leaderboard", {"limit": 100}),
        ("https://data-api.polymarket.com/volume-leaderboard", {"limit": 100}),
        ("https://gamma-api.polymarket.com/leaderboard", {"limit": 100}),
        ("https://gamma-api.polymarket.com/rankings", {"limit": 100}),
        ("https://clob.polymarket.com/leaderboard", {"limit": 100}),
        ("https://data-api.polymarket.com/traders", {"limit": 100}),
        ("https://data-api.polymarket.com/top-traders", {"limit": 100}),
    ]

    working_endpoint = None
    leaderboard_data = None

    for url, params in endpoints:
        try:
            print(f"  Trying: {url} ...")
            resp = client.get(url, params=params)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and len(data) > 0:
                    print(f"  FOUND! {len(data)} entries")
                    print(f"  Sample keys: {list(data[0].keys())[:8]}")
                    working_endpoint = (url, params)
                    leaderboard_data = data
                    break
                elif isinstance(data, dict) and data:
                    for key in ["data", "results", "leaderboard", "traders", "rankings"]:
                        if key in data and isinstance(data[key], list) and len(data[key]) > 0:
                            print(f"  FOUND! {url}['{key}'] = {len(data[key])} entries")
                            working_endpoint = (url, params)
                            leaderboard_data = data[key]
                            break
                    if leaderboard_data:
                        break
            time.sleep(0.5)
        except Exception as e:
            print(f"  Error: {e}")

    if not working_endpoint:
        print("\n  No working leaderboard endpoint found.")
        print("  Building pseudo-leaderboard from trade data instead...\n")

        trader_stats = conn.execute("""
            SELECT
                proxy_wallet,
                COUNT(*) as trade_count,
                SUM(size * price) as volume,
                COUNT(DISTINCT condition_id) as markets_traded
            FROM trades
            WHERE proxy_wallet IS NOT NULL
            GROUP BY proxy_wallet
            HAVING trade_count >= 3
            ORDER BY volume DESC
            LIMIT 1000
        """).fetchall()

        if trader_stats:
            for rank, (wallet, trades, vol, mkts) in enumerate(trader_stats, 1):
                conn.execute("""
                    INSERT OR REPLACE INTO leaderboard
                    (address, rank, profit, volume, markets_traded, name, pseudonym, window, fetched_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                """, (wallet, rank, None, vol, mkts, None, None, "derived"))
            conn.commit()
            print(f"  Built pseudo-leaderboard: {len(trader_stats)} traders")
        else:
            print("  Not enough trades yet — will rebuild after trade collection")
    else:
        # Fetch all pages from working endpoint
        total = 0
        for window in ["1d", "7d", "30d", "all"]:
            offset = 0
            while True:
                try:
                    url, base_params = working_endpoint
                    params = {**base_params, "window": window, "offset": offset}
                    time.sleep(RATE_LIMIT_DELAY)
                    resp = client.get(url, params=params)
                    if resp.status_code != 200:
                        break
                    data = resp.json()
                    if isinstance(data, dict):
                        for key in ["data", "results", "leaderboard"]:
                            if key in data:
                                data = data[key]
                                break
                    if not isinstance(data, list) or not data:
                        break
                    for e in data:
                        conn.execute("""
                            INSERT OR REPLACE INTO leaderboard
                            (address, rank, profit, volume, markets_traded, name,
                             pseudonym, window, fetched_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                        """, (
                            e.get("address") or e.get("proxyWallet") or e.get("wallet"),
                            e.get("rank"), e.get("profit") or e.get("pnl"),
                            e.get("volume"),
                            e.get("marketsTraded") or e.get("markets_traded"),
                            e.get("name"),
                            e.get("pseudonym") or e.get("username"),
                            window,
                        ))
                    total += len(data)
                    if len(data) < 100:
                        break
                    offset += 100
                except Exception as e:
                    print(f"  Error on {window}: {e}")
                    break
            conn.commit()

        print(f"  Leaderboard entries: {total:,}")

    client.close()
    final = conn.execute("SELECT COUNT(*) FROM leaderboard").fetchone()[0]
    conn.close()
    print(f"  Total in DB: {final:,}")
    return final


def rebuild_leaderboard_from_trades():
    """After trades are collected, rebuild pseudo-leaderboard with full data."""
    conn = get_connection()

    count = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    if count < 1000:
        conn.close()
        return

    print(f"\n  Rebuilding pseudo-leaderboard from {count:,} trades...")

    # Clear old derived entries
    conn.execute("DELETE FROM leaderboard WHERE window = 'derived'")

    trader_stats = conn.execute("""
        SELECT
            proxy_wallet,
            COUNT(*) as trade_count,
            SUM(size * price) as volume,
            COUNT(DISTINCT condition_id) as markets_traded
        FROM trades
        WHERE proxy_wallet IS NOT NULL
        GROUP BY proxy_wallet
        HAVING trade_count >= 3
        ORDER BY volume DESC
        LIMIT 1000
    """).fetchall()

    for rank, (wallet, trades, vol, mkts) in enumerate(trader_stats, 1):
        conn.execute("""
            INSERT OR REPLACE INTO leaderboard
            (address, rank, profit, volume, markets_traded, name, pseudonym, window, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
        """, (wallet, rank, None, vol, mkts, None, None, "derived"))

    conn.commit()
    conn.close()
    print(f"  Pseudo-leaderboard: {len(trader_stats)} traders")


def export_updated():
    """Re-export trades and leaderboard parquets."""
    import pandas as pd
    from pathlib import Path

    conn = get_connection()
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_sql("SELECT * FROM trades", conn)
    df.to_parquet(out / "trades.parquet", index=False)
    print(f"  trades.parquet: {len(df):,} rows")

    df = pd.read_sql("SELECT * FROM leaderboard", conn)
    if not df.empty:
        df.to_parquet(out / "leaderboard.parquet", index=False)
        print(f"  leaderboard.parquet: {len(df):,} rows")

    conn.close()


if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"OVERNIGHT COLLECTION — Trades + Leaderboard")
    print(f"{'='*60}")
    print(f"  Database : {DB_PATH}")
    print(f"  Size     : {os.path.getsize(DB_PATH) / (1024**3):.2f} GB")
    print(f"  Rate     : ~{1/RATE_LIMIT_DELAY:.0f} requests/sec")
    print(f"  Safe to Ctrl+C — progress is checkpointed")
    print(f"{'='*60}")

    # Step 1: Try leaderboard first (quick)
    collect_leaderboard()

    # Step 2: Trades (the overnight part)
    collect_trades()

    # Step 3: Rebuild leaderboard from full trade data
    rebuild_leaderboard_from_trades()

    # Step 4: Export
    print(f"\n  Exporting Parquet files...")
    export_updated()

    # Summary
    conn = get_connection()
    trades = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    leaders = conn.execute("SELECT COUNT(*) FROM leaderboard").fetchone()[0]
    conn.close()

    print(f"\n{'='*60}")
    print(f"COMPLETE")
    print(f"  Total trades       : {trades:,}")
    print(f"  Leaderboard entries: {leaders:,}")
    print(f"{'='*60}")
