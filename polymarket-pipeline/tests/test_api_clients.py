"""
Tests for Polymarket API clients.

Run: python -m pytest tests/ -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Gamma Client Tests ────────────────────────

class TestGammaClient:
    """Tests for the Gamma API client."""

    def test_get_events_params(self):
        """Verify correct parameter construction for /events."""
        from src.api.gamma_client import GammaClient

        client = GammaClient()

        with patch.object(client, "_get", return_value=[]) as mock:
            client.get_events(active=True, closed=False, tag_id="123", limit=50)
            mock.assert_called_once()
            args, kwargs = mock.call_args
            assert args[0] == "/events"
            params = args[1]
            assert params["active"] == "true"
            assert params["closed"] == "false"
            assert params["tag_id"] == "123"
            assert params["limit"] == 50

        client.close()

    def test_get_markets_params(self):
        """Verify correct parameter construction for /markets."""
        from src.api.gamma_client import GammaClient

        client = GammaClient()

        with patch.object(client, "_get", return_value=[]) as mock:
            client.get_markets(
                active=True, order="volume", ascending=False, limit=100
            )
            mock.assert_called_once()
            params = mock.call_args[0][1]
            assert params["active"] == "true"
            assert params["order"] == "volume"
            assert params["ascending"] == "false"

        client.close()

    def test_parse_market_response(self):
        """Verify Gamma market response parsing."""
        from src.data.schema import GammaMarket

        raw = {
            "id": "12345",
            "question": "Will it rain?",
            "conditionId": "0xabc",
            "slug": "will-it-rain",
            "outcomes": '["Yes", "No"]',
            "outcomePrices": '["0.65", "0.35"]',
            "clobTokenIds": '["token1", "token2"]',
            "active": True,
            "volume": 50000.0,
        }
        market = GammaMarket.model_validate(raw)
        assert market.question == "Will it rain?"
        assert market.condition_id == "0xabc"
        assert market.outcomes == ["Yes", "No"]
        assert market.outcome_prices == ["0.65", "0.35"]
        assert market.clob_token_ids == ["token1", "token2"]

    def test_search(self):
        """Verify search endpoint construction."""
        from src.api.gamma_client import GammaClient

        client = GammaClient()

        with patch.object(client, "_get", return_value={}) as mock:
            client.search("bitcoin", limit=10)
            mock.assert_called_once_with("/search", {"q": "bitcoin", "limit": 10})

        client.close()


# ── CLOB Client Tests ─────────────────────────

class TestCLOBClient:
    """Tests for the CLOB API client."""

    def test_get_price_params(self):
        from src.api.clob_client import CLOBClient

        client = CLOBClient()

        with patch.object(client, "_get", return_value={}) as mock:
            client.get_price("token123", side="sell")
            mock.assert_called_once_with(
                "/price", {"token_id": "token123", "side": "sell"}
            )

        client.close()

    def test_price_history_interval(self):
        from src.api.clob_client import CLOBClient

        client = CLOBClient()

        with patch.object(
            client, "_get", return_value={"history": [{"t": 1000, "p": 0.5}]}
        ) as mock:
            points = client.get_price_history("token1", interval="1d")
            params = mock.call_args[0][1]
            assert params["market"] == "token1"
            assert params["interval"] == "1d"
            assert len(points) == 1
            assert points[0].t == 1000
            assert points[0].p == 0.5

        client.close()

    def test_price_history_timestamp_range(self):
        from src.api.clob_client import CLOBClient

        client = CLOBClient()

        with patch.object(
            client, "_get", return_value={"history": []}
        ) as mock:
            client.get_price_history("token1", start_ts=1000, end_ts=2000)
            params = mock.call_args[0][1]
            assert params["startTs"] == 1000
            assert params["endTs"] == 2000
            assert "interval" not in params

        client.close()

    def test_orderbook_parsing(self):
        from src.data.schema import OrderBook

        raw = {
            "bids": [
                {"price": "0.60", "size": "100"},
                {"price": "0.59", "size": "200"},
            ],
            "asks": [
                {"price": "0.62", "size": "150"},
            ],
        }
        book = OrderBook.model_validate(raw)
        assert len(book.bids) == 2
        assert len(book.asks) == 1
        assert book.bids[0].price == "0.60"


# ── Data Client Tests ─────────────────────────

class TestDataClient:
    """Tests for the Data API client."""

    def test_get_positions_params(self):
        from src.api.data_client import DataClient

        client = DataClient()

        with patch.object(client, "_get", return_value=[]) as mock:
            client.get_positions(
                "0xabc", sort_by="CASHPNL", sort_direction="DESC"
            )
            params = mock.call_args[0][1]
            assert params["address"] == "0xabc"
            assert params["sortBy"] == "CASHPNL"

        client.close()

    def test_get_activity_params(self):
        from src.api.data_client import DataClient

        client = DataClient()

        with patch.object(client, "_get", return_value=[]) as mock:
            client.get_activity(
                "0xabc",
                activity_type="TRADE",
                side="BUY",
                limit=50,
            )
            params = mock.call_args[0][1]
            assert params["type"] == "TRADE"
            assert params["side"] == "BUY"
            assert params["limit"] == 50

        client.close()

    def test_get_leaderboard_params(self):
        from src.api.data_client import DataClient

        client = DataClient()

        with patch.object(client, "_get", return_value=[]) as mock:
            client.get_leaderboard(window="7d", limit=50)
            params = mock.call_args[0][1]
            assert params["window"] == "7d"
            assert params["limit"] == 50

        client.close()


# ── Schema Tests ──────────────────────────────

class TestSchemas:
    """Test Pydantic model validation."""

    def test_trade_parsing(self):
        from src.data.schema import Trade

        raw = {
            "proxyWallet": "0x123",
            "side": "BUY",
            "size": 100.5,
            "price": 0.65,
            "timestamp": 1700000000,
            "title": "Test market",
            "outcome": "Yes",
            "outcomeIndex": 0,
            "transactionHash": "0xhash",
        }
        trade = Trade.model_validate(raw)
        assert trade.proxy_wallet == "0x123"
        assert trade.side == "BUY"
        assert trade.size == 100.5

    def test_position_parsing(self):
        from src.data.schema import UserPosition

        raw = {
            "proxyWallet": "0x456",
            "size": 500.0,
            "avgPrice": 0.45,
            "currentValue": 250.0,
            "cashPnl": 25.0,
            "percentPnl": 11.1,
            "curPrice": 0.50,
            "title": "Will X happen?",
            "outcome": "Yes",
        }
        pos = UserPosition.model_validate(raw)
        assert pos.proxy_wallet == "0x456"
        assert pos.avg_price == 0.45
        assert pos.cash_pnl == 25.0

    def test_leaderboard_parsing(self):
        from src.data.schema import LeaderboardEntry

        raw = {
            "address": "0x789",
            "rank": 1,
            "profit": 150000.0,
            "volume": 500000.0,
            "marketsTraded": 42,
            "pseudonym": "TopTrader",
        }
        entry = LeaderboardEntry.model_validate(raw)
        assert entry.rank == 1
        assert entry.markets_traded == 42


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
