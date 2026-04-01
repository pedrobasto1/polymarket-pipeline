import sqlite3
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 40)

conn = sqlite3.connect("data/polymarket.db")

tables = ["events", "markets", "price_history", "trades", "orderbook_snapshots", "trader_profiles", "leaderboard"]

for t in tables:
    print()
    print("=" * 60)
    print(f"  {t.upper()} (first 10 rows)")
    print("=" * 60)
    try:
        df = pd.read_sql(f"SELECT * FROM {t} LIMIT 10", conn)
        if "raw_json" in df.columns:
            df = df.drop(columns=["raw_json"])
        print(df.to_string(index=False))
        count = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"\n  Total rows: {count:,}")
    except Exception as e:
        print(f"  Error: {e}")

conn.close()