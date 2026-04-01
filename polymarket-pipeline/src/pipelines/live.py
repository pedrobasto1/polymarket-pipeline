"""
Live Data Pipeline — Real-time market monitoring with WebSocket streams.

Connects to Polymarket WebSocket channels for:
  - Real-time price updates
  - Orderbook changes
  - Trade execution alerts
  - Model-based prediction alerts
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path

from config.settings import storage_config
from src.api.clob_client import CLOBClient
from src.api.gamma_client import GammaClient
from src.api.websocket_client import PolymarketWebSocket
from src.data.storage import SQLiteStore
from src.models.predictor import MarketPredictor
from src.utils.logger import get_logger

logger = get_logger("pipeline.live")


class LiveMonitor:
    """
    Real-time market monitor that combines WebSocket streams
    with periodic API polling and model predictions.

    Usage:
        monitor = LiveMonitor()
        monitor.add_markets(["token_id_1", "token_id_2"])
        await monitor.run(duration=3600)  # Run for 1 hour
    """

    def __init__(self, predictor: MarketPredictor | None = None):
        self.ws = PolymarketWebSocket()
        self.gamma = GammaClient()
        self.clob = CLOBClient()
        self.predictor = predictor
        self.store = SQLiteStore()

        # State tracking
        self.price_cache: dict[str, float] = {}
        self.update_count: dict[str, int] = defaultdict(int)
        self._alerts: list[dict] = []

    def add_markets(self, token_ids: list[str]):
        """Register tokens for real-time monitoring."""
        asyncio.get_event_loop().run_until_complete(
            self.ws.subscribe_market(token_ids, self._on_update)
        )
        logger.info(f"Registered {len(token_ids)} tokens for monitoring")

    def add_top_markets(self, n: int = 20):
        """Auto-register the top N markets by volume."""
        events = self.gamma.get_events(
            active=True,
            closed=False,
            order="volume_24hr",
            ascending=False,
            limit=n,
        )

        token_ids = []
        for event in events:
            if event.markets:
                for market in event.markets:
                    if market.clob_token_ids:
                        token_ids.append(market.clob_token_ids[0])

        if token_ids:
            asyncio.get_event_loop().run_until_complete(
                self.ws.subscribe_market(token_ids, self._on_update)
            )
        logger.info(f"Auto-registered {len(token_ids)} top market tokens")

    async def _on_update(self, msg: dict):
        """Process incoming WebSocket update."""
        event_type = msg.get("event_type", "unknown")
        token_id = msg.get("market", msg.get("asset_id", "unknown"))

        self.update_count[token_id] += 1

        if event_type == "price_change":
            new_price = msg.get("price")
            if new_price is not None:
                old_price = self.price_cache.get(token_id)
                self.price_cache[token_id] = float(new_price)

                if old_price is not None:
                    change = float(new_price) - old_price
                    if abs(change) >= 0.05:
                        alert = {
                            "type": "large_price_move",
                            "token_id": token_id,
                            "old_price": old_price,
                            "new_price": float(new_price),
                            "change": change,
                            "timestamp": time.time(),
                        }
                        self._alerts.append(alert)
                        logger.info(
                            f"ALERT: Large move on {token_id[:20]}... "
                            f"{old_price:.3f} → {new_price:.3f} ({change:+.3f})"
                        )

        elif event_type == "trade":
            size = msg.get("size", 0)
            if size and float(size) >= 1000:
                logger.info(
                    f"Large trade: {token_id[:20]}... "
                    f"size={size} side={msg.get('side', '?')}"
                )

    async def run(self, duration: float | None = None):
        """
        Start the live monitoring loop.

        Args:
          duration — Run for N seconds, or None for indefinite
        """
        logger.info("Starting live monitor...")
        logger.info(f"Duration: {duration}s" if duration else "Running indefinitely")

        await self.ws.listen(duration=duration)

        logger.info(f"Monitor stopped. Total updates: {sum(self.update_count.values())}")
        logger.info(f"Alerts generated: {len(self._alerts)}")

    def get_alerts(self) -> list[dict]:
        return self._alerts

    def get_stats(self) -> dict:
        return {
            "tokens_monitored": len(self.update_count),
            "total_updates": sum(self.update_count.values()),
            "alerts": len(self._alerts),
            "cached_prices": len(self.price_cache),
        }

    def close(self):
        self.ws.stop()
        self.gamma.close()
        self.clob.close()
        self.store.close()


def run_live_pipeline(
    duration: float = 3600,
    top_n_markets: int = 20,
    model_path: Path | None = None,
):
    """
    Run the live monitoring pipeline.

    Args:
      duration       — How long to run in seconds
      top_n_markets  — Number of top markets to monitor
      model_path     — Path to trained model (optional)
    """
    predictor = None
    if model_path and model_path.exists():
        predictor = MarketPredictor()
        predictor.load(model_path)
        logger.info("Loaded prediction model")

    monitor = LiveMonitor(predictor=predictor)
    monitor.add_top_markets(n=top_n_markets)

    try:
        asyncio.run(monitor.run(duration=duration))
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        stats = monitor.get_stats()
        logger.info(f"Session stats: {stats}")
        monitor.close()
