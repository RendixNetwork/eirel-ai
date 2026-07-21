from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any, Generic, TypeVar

T = TypeVar("T")

# Dashboard cache keys vary with run_id, miner hotkey, and pagination, so the
# keyspace grows over the lifetime of the process. ``get()`` only evicts the
# single key it is asked for, so without an active sweep and a hard cap,
# expired entries for keys that are never fetched again are never reclaimed —
# a slow leak that climbs the owner-api pod to its memory limit and OOMKills it
# after a few days. The periodic sweep reclaims lapsed entries in bulk; the cap
# bounds worst-case memory regardless of how fast the keyspace churns.
_DEFAULT_MAX_ENTRIES = 512
_SWEEP_INTERVAL_SECONDS = 30.0


class TTLCache(Generic[T]):
    def __init__(
        self,
        default_ttl_seconds: float = 30.0,
        *,
        max_entries: int = _DEFAULT_MAX_ENTRIES,
    ) -> None:
        self._default_ttl = default_ttl_seconds
        self._max_entries = max(1, max_entries)
        # Insertion-ordered so that, once the cap is hit and a sweep has not
        # freed enough room, we can evict the oldest entry deterministically.
        self._store: OrderedDict[tuple[Any, ...], tuple[float, T]] = OrderedDict()
        self._last_sweep = time.monotonic()

    def get(self, key: tuple[Any, ...]) -> T | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if expires_at < time.monotonic():
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: tuple[Any, ...], value: T, ttl: float | None = None) -> None:
        now = time.monotonic()
        # Periodic full sweep: reclaim every lapsed entry, not just the one a
        # caller happens to read back. This is what stops a churning keyspace
        # (new run_ids, new hotkeys, paginated views) from accumulating dead
        # entries indefinitely.
        if now - self._last_sweep >= _SWEEP_INTERVAL_SECONDS:
            self._sweep(now)
        expires_at = now + (ttl if ttl is not None else self._default_ttl)
        self._store[key] = (expires_at, value)
        self._store.move_to_end(key)
        # Hard backstop between sweeps: never retain more than the cap, evicting
        # oldest-first so the live working set survives.
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)

    def _sweep(self, now: float) -> None:
        expired = [k for k, (expires_at, _) in self._store.items() if expires_at < now]
        for k in expired:
            self._store.pop(k, None)
        self._last_sweep = now

    def clear(self) -> None:
        self._store.clear()
        self._last_sweep = time.monotonic()
