"""
Gamma API Client — Market Discovery & Metadata.

Base URL: https://gamma-api.polymarket.com
All endpoints are public, no authentication required.
"""
from __future__ import annotations

from typing import Any, Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import api_config
from src.data.schema import GammaEvent, GammaMarket, Tag
from src.utils.logger import get_logger
from src.utils.rate_limiter import RateLimiter

logger = get_logger("gamma_client")


class GammaClient:
    """
    Client for the Gamma API (market metadata & discovery).

    Endpoints covered:
      GET /events          — List/filter events (with embedded markets)
      GET /events/slug/{s} — Single event by slug
      GET /markets         — List/filter markets
      GET /markets/slug/{s}— Single market by slug
      GET /tags            — All available tags
      GET /sports          — Sports metadata
      GET /search          — Full-text search
    """

    def __init__(self):
        self.base = api_config.GAMMA_BASE
        self.limiter = RateLimiter(api_config.GAMMA_RPS)
        self.client = httpx.Client(
            base_url=self.base,
            timeout=api_config.REQUEST_TIMEOUT,
            headers={"Accept": "application/json"},
        )

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ── Internal ──────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, max=10))
    def _get(self, path: str, params: dict | None = None) -> Any:
        self.limiter.acquire_sync()
        resp = self.client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()

    # ── Events ────────────────────────────────

    def get_events(
        self,
        active: bool | None = None,
        closed: bool | None = None,
        archived: bool | None = None,
        tag_id: str | None = None,
        slug: str | None = None,
        order: str | None = None,
        ascending: bool | None = None,
        limit: int = 100,
        offset: int = 0,
        related_tags: bool = False,
    ) -> list[GammaEvent]:
        """
        GET /events — Paginated event listing with optional filters.

        Params:
          active       — Filter by active status
          closed       — Filter by closed status
          archived     — Filter archived events
          tag_id       — Filter by tag ID
          slug         — Filter by slug
          order        — Sort field (volume, volume_24hr, liquidity, created_at, etc.)
          ascending    — Sort direction
          limit/offset — Pagination (max 500)
          related_tags — Include related tag data
        """
        params = {"limit": min(limit, 500), "offset": offset}
        if active is not None:
            params["active"] = str(active).lower()
        if closed is not None:
            params["closed"] = str(closed).lower()
        if archived is not None:
            params["archived"] = str(archived).lower()
        if tag_id:
            params["tag_id"] = tag_id
        if slug:
            params["slug"] = slug
        if order:
            params["order"] = order
        if ascending is not None:
            params["ascending"] = str(ascending).lower()
        if related_tags:
            params["related_tags"] = "true"

        data = self._get("/events", params)
        if isinstance(data, list):
            return [GammaEvent.model_validate(e) for e in data]
        return []

    def get_event_by_slug(self, slug: str) -> GammaEvent | None:
        """GET /events/slug/{slug} — Fetch a single event by its slug."""
        try:
            data = self._get(f"/events/slug/{slug}")
            return GammaEvent.model_validate(data)
        except httpx.HTTPStatusError:
            return None

    def get_all_events(
        self,
        active: bool | None = True,
        closed: bool | None = None,
        order: str = "volume",
        ascending: bool = False,
        max_pages: int = 50,
    ) -> list[GammaEvent]:
        """Paginate through ALL events matching criteria."""
        all_events = []
        offset = 0
        page_size = 500
        for _ in range(max_pages):
            batch = self.get_events(
                active=active,
                closed=closed,
                order=order,
                ascending=ascending,
                limit=page_size,
                offset=offset,
            )
            if not batch:
                break
            all_events.extend(batch)
            logger.info(f"Fetched {len(all_events)} events so far...")
            if len(batch) < page_size:
                break
            offset += page_size
        return all_events

    # ── Markets ───────────────────────────────

    def get_markets(
        self,
        active: bool | None = None,
        closed: bool | None = None,
        slug: str | None = None,
        condition_id: str | None = None,
        tag_id: str | None = None,
        order: str | None = None,
        ascending: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[GammaMarket]:
        """
        GET /markets — Paginated market listing.

        Params:
          active, closed    — Status filters
          slug              — Filter by slug
          condition_id      — Filter by condition ID
          tag_id            — Filter by tag
          order             — Sort field
          ascending         — Sort direction
          limit/offset      — Pagination
        """
        params = {"limit": min(limit, 500), "offset": offset}
        if active is not None:
            params["active"] = str(active).lower()
        if closed is not None:
            params["closed"] = str(closed).lower()
        if slug:
            params["slug"] = slug
        if condition_id:
            params["condition_id"] = condition_id
        if tag_id:
            params["tag_id"] = tag_id
        if order:
            params["order"] = order
        if ascending is not None:
            params["ascending"] = str(ascending).lower()

        data = self._get("/markets", params)
        if isinstance(data, list):
            return [GammaMarket.model_validate(m) for m in data]
        return []

    def get_market_by_slug(self, slug: str) -> GammaMarket | None:
        """GET /markets/slug/{slug}"""
        try:
            data = self._get(f"/markets/slug/{slug}")
            return GammaMarket.model_validate(data)
        except httpx.HTTPStatusError:
            return None

    def get_all_markets(
        self,
        active: bool | None = None,
        closed: bool | None = None,
        max_pages: int = 100,
    ) -> list[GammaMarket]:
        """Paginate through ALL markets."""
        all_markets = []
        offset = 0
        page_size = 500
        for _ in range(max_pages):
            batch = self.get_markets(
                active=active,
                closed=closed,
                limit=page_size,
                offset=offset,
            )
            if not batch:
                break
            all_markets.extend(batch)
            logger.info(f"Fetched {len(all_markets)} markets so far...")
            if len(batch) < page_size:
                break
            offset += page_size
        return all_markets

    # ── Tags & Sports ─────────────────────────

    def get_tags(self) -> list[Tag]:
        """GET /tags — All available tags for filtering."""
        data = self._get("/tags")
        if isinstance(data, list):
            return [Tag.model_validate(t) for t in data]
        return []

    def get_sports(self) -> list[dict]:
        """GET /sports — Sports metadata with tag IDs, images, resolution sources."""
        data = self._get("/sports")
        return data if isinstance(data, list) else []

    # ── Search ────────────────────────────────

    def search(self, query: str, limit: int = 20) -> dict:
        """
        GET /search — Full-text search across markets, events, and profiles.

        Returns a dict with keys like 'markets', 'events', 'profiles'.
        """
        return self._get("/search", {"q": query, "limit": limit})
