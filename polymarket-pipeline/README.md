# Polymarket Data Pipeline & Predictive Model

A comprehensive Python codebase that consumes **all three Polymarket APIs** (Gamma, CLOB, Data) to build rich historical datasets and train predictive models for market outcomes.

## Architecture

```
polymarket-pipeline/
├── config/
│   └── settings.py          # Central configuration & API URLs
├── src/
│   ├── api/
│   │   ├── gamma_client.py   # Gamma API — market discovery & metadata
│   │   ├── clob_client.py    # CLOB API — prices, orderbooks, history
│   │   ├── data_client.py    # Data API — positions, trades, leaderboards
│   │   └── websocket_client.py  # Real-time WebSocket streams
│   ├── data/
│   │   ├── collector.py      # Orchestrates data collection across APIs
│   │   ├── schema.py         # Pydantic models for all entities
│   │   └── storage.py        # SQLite/Parquet storage layer
│   ├── models/
│   │   ├── features.py       # Feature engineering from raw data
│   │   ├── predictor.py      # ML models (XGBoost, LightGBM, Logistic)
│   │   └── evaluation.py     # Backtesting & metrics
│   ├── pipelines/
│   │   ├── historical.py     # Full historical data pipeline
│   │   ├── live.py           # Live data streaming pipeline
│   │   └── training.py       # Model training pipeline
│   └── utils/
│       ├── rate_limiter.py   # Respectful rate limiting
│       └── logger.py         # Structured logging
├── notebooks/
│   └── exploration.py        # Data exploration script
├── tests/
│   └── test_api_clients.py   # API client tests
├── requirements.txt
├── main.py                   # CLI entry point
└── README.md
```

## API Coverage

### Gamma API (`https://gamma-api.polymarket.com`)
- `GET /events` — Paginated events with filtering (active, closed, tag, category)
- `GET /events/slug/{slug}` — Single event by slug
- `GET /markets` — Paginated markets with filtering
- `GET /markets/slug/{slug}` — Single market by slug
- `GET /tags` — All available tags
- `GET /sports` — Sports metadata
- `GET /search` — Full-text search across markets/events/profiles

### CLOB API (`https://clob.polymarket.com`)
- `GET /price` — Current price for a token
- `GET /prices` — Batch prices for multiple tokens
- `GET /book` — Full orderbook for a token
- `GET /books` — Batch orderbooks
- `GET /midpoint` — Midpoint price
- `GET /midpoints` — Batch midpoints
- `GET /spread` — Current spread
- `GET /spreads` — Batch spreads
- `GET /last-trade-price` — Last executed trade price
- `GET /prices-history` — Historical price timeseries (interval or timestamp range)
- `GET /tick-size` — Minimum tick size for a token

### Data API (`https://data-api.polymarket.com`)
- `GET /positions` — User positions (filterable by market/event)
- `GET /activity` — User on-chain activity (trades, splits, merges, redeems)
- `GET /trades` — Trade history by user or market
- `GET /holders` — Top holders for a market
- `GET /leaderboard` — Profit/volume leaderboard rankings
- `GET /markets-traded` — Count of markets a user has traded
- `GET /value` — Total value of user positions
- `GET /search` — Search markets, events, profiles

## Quick Start
```bash
# 1. Navigate into the project folder
cd polymarket-pipeline

# 2. Install dependencies
pip install -r requirements.txt

# 3. Collect all active + resolved markets and build dataset (the overnight run)
python main.py collect

# 4. Check what you've collected so far
python main.py explore

# 5. Train predictive models on collected data
python main.py train

# 6. Generate predictions for active markets
python main.py predict

# 7. Run live WebSocket monitoring (optional)
python main.py live
```

## No API Key Required for Data Collection
All Gamma and Data API endpoints are fully public. Only CLOB trading endpoints (placing orders) require authentication.
