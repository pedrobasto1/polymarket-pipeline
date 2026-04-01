"""
CLOB API Client — Prices, Orderbooks, and Historical Timeseries.

Base URL: https://clob.polymarket.com
Public endpoints (no auth): price, book, midpoint, spread, prices-history, tick-size
Authenticated endpoints: order placement, cancellation (not covered here)
"""
from __future__ import annotations

from typing import Any, Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import api_config
from src.data.schema import CLOBPrice, OrderBook, PricePoint, SpreadData
from src.utils.logger import get_logger
from src.utils.rate_limiter import RateLimiter

logger = get_logger("clob_client")


class CLOBClient:
    """
    Client for the CLOB (Central Limit Order Book) API.

    Endpoints covered:
      GET /price            — Current price for a token
      GET /prices           — Batch prices for multiple tokens
      GET /book             — Full orderbook for a token
      GET /books            — Batch orderbooks
      GET /midpoint         — Midpoint price
      GET /midpoints        — Batch midpoints
      GET /spread           — Current spread
      GET /spreads          — Batch spreads
      GET /last-trade-price — Last executed trade price
      GET /prices-history   — Historical price timeseries
      GET /tick-size        — Minimum tick size
    """

    def __init__(self):
        self.base = api_config.CLOB_BASE
        self.limiter = RateLimiter(api_config.CLOB_RPS)
        self._init_client()

    def _init_client(self):
        """Create (or recreate) the HTTP client with fresh connections."""
        if hasattr(self, "client") and self.client:
            try:
                self.client.close()
            except Exception:
                pass
        self.client = httpx.Client(
            base_url=self.base,
            timeout=httpx.Timeout(api_config.REQUEST_TIMEOUT, connect=10.0),
            headers={"Accept": "application/json"},
            limits=httpx.Limits(
                max_connections=10,
                max_keepalive_connections=5,
                keepalive_expiry=60,
            ),
        )
        self._request_count = 0

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        reraise=True,
    )
    def _get(self, path: str, params: dict | None = None) -> Any:
        self.limiter.acquire_sync()
        # Recycle the HTTP client every 5000 requests to avoid stale connections
        self._request_count += 1
        if self._request_count % 5000 == 0:
            logger.info("Recycling HTTP client connection pool...")
            self._init_client()
        try:
            resp = self.client.get(path, params=params)
            resp.raise_for_status()
            return resp.json()
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.PoolTimeout) as e:
            logger.warning(f"Connection error on {path}, recycling client: {e}")
            self._init_client()
            raise  # let tenacity retry

    # ── Single Token Endpoints ────────────────

    def get_price(self, token_id: str, side: str = "buy") -> dict:
        """
        GET /price — Current best price for a token.
        Args:
          token_id — CLOB token ID (from Gamma API's clobTokenIds)
          side     — "buy" or "sell"
        """
        return self._get("/price", {"token_id": token_id, "side": side})

    def get_midpoint(self, token_id: str) -> dict:
        """GET /midpoint — Midpoint between best bid and ask."""
        return self._get("/midpoint", {"token_id": token_id})

    def get_spread(self, token_id: str) -> dict:
        """GET /spread — Current bid-ask spread."""
        return self._get("/spread", {"token_id": token_id})

    def get_last_trade_price(self, token_id: str) -> dict:
        """GET /last-trade-price — Price of the last executed trade."""
        return self._get("/last-trade-price", {"token_id": token_id})

    def get_tick_size(self, token_id: str) -> dict:
        """GET /tick-size — Minimum tick increment for orders."""
        return self._get("/tick-size", {"token_id": token_id})

    def get_orderbook(self, token_id: str) -> OrderBook:
        """GET /book — Full orderbook snapshot (bids + asks)."""
        data = self._get("/book", {"token_id": token_id})
        return OrderBook.model_validate(data)

    # ── Batch Endpoints ───────────────────────

    def get_prices_batch(self, token_ids: list[str]) -> list[dict]:
        """GET /prices — Batch prices for multiple tokens."""
        # The API expects token_ids as a JSON array query param
        import json
        return self._get("/prices", {"token_ids": json.dumps(token_ids)})

    def get_midpoints_batch(self, token_ids: list[str]) -> list[dict]:
        """GET /midpoints — Batch midpoints."""
        import json
        return self._get("/midpoints", {"token_ids": json.dumps(token_ids)})

    def get_spreads_batch(self, token_ids: list[str]) -> list[dict]:
        """GET /spreads — Batch spreads."""
        import json
        return self._get("/spreads", {"token_ids": json.dumps(token_ids)})

    def get_orderbooks_batch(self, token_ids: list[str]) -> list[dict]:
        """GET /books — Batch orderbooks."""
        import json
        return self._get("/books", {"token_ids": json.dumps(token_ids)})

    # ── Historical Timeseries ─────────────────

    def get_price_history(
        self,
        token_id: str,
        interval: str | None = None,
        start_ts: int | None = None,
        end_ts: int | None = None,
        fidelity: int | None = None,
    ) -> list[PricePoint]:
        """
        GET /prices-history — Historical price timeseries for a token.

        Two modes:
          1. By interval (relative): interval = "1h", "6h", "1d", "1w", "1m"
             Returns price data for the last N period.
          2. By timestamp range: start_ts + end_ts (Unix timestamps)
             Returns price data between two absolute times.

        Args:
          token_id  — CLOB token ID
          interval  — Relative time window: "1h", "6h", "1d", "1w", "1m"
          start_ts  — Start Unix timestamp (for absolute range)
          end_ts    — End Unix timestamp (for absolute range)
          fidelity  — Granularity in seconds (default varies by interval)

        Returns:
          List of PricePoint(t=timestamp, p=price) objects.
        """
        params: dict[str, Any] = {"market": token_id}

        if interval:
            params["interval"] = interval
        elif start_ts and end_ts:
            params["startTs"] = start_ts
            params["endTs"] = end_ts
        else:
            params["interval"] = "max"

        if fidelity:
            params["fidelity"] = fidelity

        data = self._get("/prices-history", params)

        # Response is {"history": [{"t": ..., "p": ...}, ...]}
        history = data.get("history", []) if isinstance(data, dict) else data
        if isinstance(history, list):
            return [PricePoint.model_validate(p) for p in history]
        return []

    def get_full_price_history(self, token_id: str) -> list[PricePoint]:
        """Get ALL available price history for a token (max interval)."""
        return self.get_price_history(token_id, interval="max")

    # ── Convenience ───────────────────────────

    def get_market_snapshot(self, token_id: str) -> dict:
        """
        Get a complete snapshot of a market's CLOB state:
        price, midpoint, spread, last trade, and orderbook depth.
        All values are extracted as scalars safe for SQLite storage.
        """
        snapshot = {}

        def _extract_float(data, *keys):
            """Safely extract a float from a dict response, trying multiple keys."""
            if isinstance(data, (int, float)):
                return float(data)
            if isinstance(data, dict):
                for k in keys:
                    if k in data:
                        try:
                            return float(data[k])
                        except (TypeError, ValueError):
                            continue
            return None

        try:
            raw = self.get_price(token_id)
            snapshot["price"] = _extract_float(raw, "price", "p")
        except Exception as e:
            logger.warning(f"Failed to get price for {token_id}: {e}")

        try:
            raw = self.get_midpoint(token_id)
            snapshot["midpoint"] = _extract_float(raw, "mid", "midpoint", "price")
        except Exception as e:
            logger.warning(f"Failed to get midpoint for {token_id}: {e}")

        try:
            raw = self.get_spread(token_id)
            snapshot["spread"] = _extract_float(raw, "spread")
        except Exception as e:
            logger.warning(f"Failed to get spread for {token_id}: {e}")

        try:
            raw = self.get_last_trade_price(token_id)
            snapshot["last_trade"] = _extract_float(raw, "price", "last_trade_price")
        except Exception as e:
            logger.warning(f"Failed to get last trade for {token_id}: {e}")

        try:
            book = self.get_orderbook(token_id)
            snapshot["book_bids"] = len(book.bids) if book.bids else 0
            snapshot["book_asks"] = len(book.asks) if book.asks else 0
            if book.bids:
                snapshot["best_bid"] = float(book.bids[0].price)
                snapshot["total_bid_depth"] = sum(float(b.size) for b in book.bids)
            if book.asks:
                snapshot["best_ask"] = float(book.asks[0].price)
                snapshot["total_ask_depth"] = sum(float(a.size) for a in book.asks)
        except Exception as e:
            logger.warning(f"Failed to get orderbook for {token_id}: {e}")

        return snapshot
