"""
Async-aware rate limiter using token bucket algorithm.
"""
import asyncio
import time
from collections import defaultdict


class RateLimiter:
    """Token bucket rate limiter for API requests."""

    def __init__(self, requests_per_second: float = 10.0):
        self.rps = requests_per_second
        self.min_interval = 1.0 / requests_per_second
        self._last_request = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request
            if elapsed < self.min_interval:
                await asyncio.sleep(self.min_interval - elapsed)
            self._last_request = time.monotonic()

    def acquire_sync(self):
        now = time.monotonic()
        elapsed = now - self._last_request
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request = time.monotonic()


class MultiRateLimiter:
    """Manages rate limiters for multiple API endpoints."""

    def __init__(self):
        self._limiters: dict[str, RateLimiter] = {}

    def register(self, name: str, rps: float):
        self._limiters[name] = RateLimiter(rps)

    async def acquire(self, name: str):
        if name in self._limiters:
            await self._limiters[name].acquire()

    def acquire_sync(self, name: str):
        if name in self._limiters:
            self._limiters[name].acquire_sync()
