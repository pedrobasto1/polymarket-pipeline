"""
Data API Client — User positions, trades, activity, leaderboards, holders.

Base URL: https://data-api.polymarket.com
All endpoints are public — no authentication required.
"""
from __future__ import annotations

from typing import Any, Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import api_config
from src.data.schema import (
    ActivityItem,
    LeaderboardEntry,
    MarketHolder,
    Trade,
    UserPosition,
)
from src.utils.logger import get_logger
from src.utils.rate_limiter import RateLimiter

logger = get_logger("data_client")


class DataClient:
    """
    Client for the Polymarket Data API.

    Endpoints covered:
      GET /positions       — User positions with filtering
      GET /activity        — User on-chain activity
      GET /trades          — Trade history (by user or by market)
      GET /holders         — Top holders for a market
      GET /leaderboard     — Profit/volume leaderboard
      GET /markets-traded  — Count of markets traded by a user
      GET /value           — Total portfolio value for a user
      GET /search          — Search markets, events, profiles
    """

    def __init__(self):
        self.base = api_config.DATA_BASE
        self.limiter = RateLimiter(api_config.DATA_RPS)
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
        try:
            resp = self.client.get(path, params=params)
            resp.raise_for_status()
            return resp.json()
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.PoolTimeout) as e:
            logger.warning(f"Connection error on {path}, retrying: {e}")
            raise

    # ── Positions ─────────────────────────────

    def get_positions(
        self,
        address: str,
        market: str | None = None,
        event_slug: str | None = None,
        sort_by: str = "CURRENT",
        sort_direction: str = "DESC",
        limit: int = 100,
        offset: int = 0,
        redeemable: bool | None = None,
    ) -> list[UserPosition]:
        """
        GET /positions — Fetch current positions for a user address.

        Args:
          address        — Proxy wallet or EOA address
          market         — Filter by market condition ID
          event_slug     — Filter by event slug
          sort_by        — TOKENS, CURRENT, INITIAL, CASHPNL, PERCENTPNL,
                           TITLE, RESOLVING, PRICE
          sort_direction — ASC or DESC
          limit/offset   — Pagination
          redeemable     — Filter for redeemable positions only
        """
        params: dict[str, Any] = {
            "address": address,
            "sortBy": sort_by,
            "sortDirection": sort_direction,
            "limit": limit,
            "offset": offset,
        }
        if market:
            params["market"] = market
        if event_slug:
            params["eventSlug"] = event_slug
        if redeemable is not None:
            params["redeemable"] = str(redeemable).lower()

        data = self._get("/positions", params)
        if isinstance(data, list):
            return [UserPosition.model_validate(p) for p in data]
        return []

    def get_all_positions(self, address: str, **kwargs) -> list[UserPosition]:
        """Paginate through all positions for a user."""
        all_pos = []
        offset = 0
        while True:
            batch = self.get_positions(address, offset=offset, **kwargs)
            if not batch:
                break
            all_pos.extend(batch)
            if len(batch) < 100:
                break
            offset += 100
        return all_pos

    # ── Trades ────────────────────────────────

    def get_trades(
        self,
        address: str | None = None,
        market: str | None = None,
        before: int | None = None,
        after: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Trade]:
        """
        GET /trades — Trade history filterable by user or market.

        Args:
          address   — Filter by user address
          market    — Filter by market condition ID
          before    — Trades before this Unix timestamp
          after     — Trades after this Unix timestamp
          limit     — Page size
          offset    — Pagination offset
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if address:
            params["address"] = address
        if market:
            params["market"] = market
        if before:
            params["before"] = before
        if after:
            params["after"] = after

        data = self._get("/trades", params)
        if isinstance(data, list):
            return [Trade.model_validate(t) for t in data]
        return []

    def get_all_trades(
        self,
        address: str | None = None,
        market: str | None = None,
        max_pages: int = 50,
    ) -> list[Trade]:
        """Paginate through all trades for a user or market."""
        all_trades = []
        offset = 0
        for _ in range(max_pages):
            batch = self.get_trades(
                address=address, market=market, limit=100, offset=offset
            )
            if not batch:
                break
            all_trades.extend(batch)
            logger.info(f"Fetched {len(all_trades)} trades...")
            if len(batch) < 100:
                break
            offset += 100
        return all_trades

    # ── Activity ──────────────────────────────

    def get_activity(
        self,
        address: str,
        activity_type: str | None = None,
        condition_id: str | None = None,
        before: int | None = None,
        after: int | None = None,
        side: str | None = None,
        sort_by: str = "TIMESTAMP",
        sort_direction: str = "DESC",
        limit: int = 100,
        offset: int = 0,
    ) -> list[ActivityItem]:
        """
        GET /activity — User on-chain activity feed.

        Args:
          address       — User wallet address
          activity_type — Filter: TRADE, SPLIT, MERGE, REDEEM, REWARD,
                          CONVERSION, MAKER_REBATE, YIELD
          condition_id  — Filter by market condition ID
          before/after  — Unix timestamp window
          side          — BUY or SELL
          sort_by       — TIMESTAMP, TOKENS, CASH
          sort_direction— ASC or DESC
        """
        params: dict[str, Any] = {
            "address": address,
            "sortBy": sort_by,
            "sortDirection": sort_direction,
            "limit": limit,
            "offset": offset,
        }
        if activity_type:
            params["type"] = activity_type
        if condition_id:
            params["conditionId"] = condition_id
        if before:
            params["before"] = before
        if after:
            params["after"] = after
        if side:
            params["side"] = side

        data = self._get("/activity", params)
        if isinstance(data, list):
            return [ActivityItem.model_validate(a) for a in data]
        return []

    # ── Holders ───────────────────────────────

    def get_holders(
        self,
        condition_id: str,
        outcome: str = "Yes",
        limit: int = 100,
        offset: int = 0,
    ) -> list[MarketHolder]:
        """
        GET /holders — Top holders of a specific market outcome.

        Args:
          condition_id — Market condition ID
          outcome      — "Yes" or "No"
          limit/offset — Pagination
        """
        params: dict[str, Any] = {
            "conditionId": condition_id,
            "outcome": outcome,
            "limit": limit,
            "offset": offset,
        }
        data = self._get("/holders", params)
        if isinstance(data, list):
            return [MarketHolder.model_validate(h) for h in data]
        return []

    # ── Leaderboard ───────────────────────────

    def get_leaderboard(
        self,
        window: str = "all",
        limit: int = 100,
        offset: int = 0,
    ) -> list[LeaderboardEntry]:
        """
        GET /leaderboard — Top traders by profit or volume.

        Args:
          window — Time window: "1d", "7d", "30d", "all"
          limit  — Number of entries (max 100)
          offset — Pagination offset
        """
        params: dict[str, Any] = {
            "window": window,
            "limit": limit,
            "offset": offset,
        }
        data = self._get("/leaderboard", params)
        if isinstance(data, list):
            return [LeaderboardEntry.model_validate(e) for e in data]
        return []

    # ── User Stats ────────────────────────────

    def get_markets_traded(self, address: str) -> int:
        """GET /markets-traded — Total count of markets a user has traded."""
        data = self._get("/markets-traded", {"address": address})
        if isinstance(data, dict):
            return data.get("count", 0)
        return 0

    def get_portfolio_value(self, address: str) -> dict:
        """GET /value — Total value of a user's positions."""
        return self._get("/value", {"address": address})

    # ── Search ────────────────────────────────

    def search(self, query: str, limit: int = 20) -> dict:
        """GET /search — Search markets, events, and profiles."""
        return self._get("/search", {"q": query, "limit": limit})
