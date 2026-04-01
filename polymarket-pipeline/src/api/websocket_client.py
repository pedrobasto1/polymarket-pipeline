"""
WebSocket Client — Real-time market and price streams.

Channels:
  wss://ws-subscriptions-clob.polymarket.com/ws/market — Orderbook + price updates
  wss://ws-live-data.polymarket.com                    — Crypto prices, comments
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Optional

from config.settings import api_config
from src.utils.logger import get_logger

logger = get_logger("ws_client")


class PolymarketWebSocket:
    """
    Real-time WebSocket client for Polymarket CLOB streams.

    Usage:
        async def on_price(data):
            print(f"Price update: {data}")

        ws = PolymarketWebSocket()
        await ws.subscribe_market("TOKEN_ID_HERE", on_price)
        await ws.listen()
    """

    def __init__(self):
        self.market_ws_url = f"{api_config.WS_CLOB}/market"
        self.rtds_ws_url = api_config.WS_RTDS
        self._callbacks: dict[str, list[Callable]] = {}
        self._ws = None
        self._running = False

    async def subscribe_market(
        self,
        token_ids: list[str],
        callback: Callable[[dict], Any],
    ):
        """
        Subscribe to real-time orderbook and price updates for tokens.

        The market WebSocket channel emits:
          - price_change: When midpoint/best bid/ask changes
          - book_change: When orderbook depth changes
          - trade: When a trade executes

        Args:
          token_ids — List of CLOB token IDs to subscribe to
          callback  — Async or sync function called with each update
        """
        for tid in token_ids:
            self._callbacks.setdefault(tid, []).append(callback)

    async def listen(self, duration: float | None = None):
        """
        Connect to WebSocket and dispatch events to subscribers.

        Args:
          duration — Listen for N seconds, or None for forever
        """
        try:
            import websockets
        except ImportError:
            logger.error("websockets package required: pip install websockets")
            return

        self._running = True
        token_ids = list(self._callbacks.keys())
        if not token_ids:
            logger.warning("No subscriptions registered")
            return

        logger.info(f"Connecting to {self.market_ws_url}...")

        async with websockets.connect(
            self.market_ws_url,
            ping_interval=api_config.WS_PING_INTERVAL,
        ) as ws:
            # Send subscription message
            sub_msg = {
                "type": "subscribe",
                "channel": "market",
                "markets": token_ids,
            }
            await ws.send(json.dumps(sub_msg))
            logger.info(f"Subscribed to {len(token_ids)} token(s)")

            start = asyncio.get_event_loop().time()
            async for raw in ws:
                if not self._running:
                    break
                if duration and (asyncio.get_event_loop().time() - start) > duration:
                    break

                try:
                    msg = json.loads(raw)
                    event_type = msg.get("event_type", "unknown")
                    market = msg.get("market", msg.get("asset_id", ""))

                    for cb in self._callbacks.get(market, []):
                        if asyncio.iscoroutinefunction(cb):
                            await cb(msg)
                        else:
                            cb(msg)

                except json.JSONDecodeError:
                    logger.warning(f"Non-JSON WebSocket message: {raw[:100]}")
                except Exception as e:
                    logger.error(f"Error processing WS message: {e}")

    def stop(self):
        """Stop the listener loop."""
        self._running = False
