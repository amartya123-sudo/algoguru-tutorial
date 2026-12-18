import copy
import hashlib
import re
import time
from typing import Any, Callable


def normalize_prompt(prompt: str) -> str:
    """Collapse repeated whitespace and lowercase prompt text for cache matching."""
    return re.sub(r"\s+", " ", prompt.strip().lower())


class ResponseCache:
    """In-memory normalized prompt response cache keyed by (prompt, model) with TTL."""

    def __init__(
        self,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock or time.monotonic
        self._store: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.expirations = 0

    def _make_key(self, prompt: str, model: str) -> str:
        norm_prompt = normalize_prompt(prompt)
        norm_model = model.strip().lower()
        return hashlib.sha256(f"{norm_model}::{norm_prompt}".encode("utf-8")).hexdigest()

    def get(self, prompt: str, model: str) -> Any | None:
        """Retrieve a non-expired cached value, updating hits/misses/expirations."""
        key = self._make_key(prompt, model)
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None

        if self._clock() >= entry["expires_at"]:
            del self._store[key]
            self.misses += 1
            self.expirations += 1
            return None

        self.hits += 1
        return copy.deepcopy(entry["value"])

    def set(
        self,
        prompt: str,
        model: str,
        value: Any,
        ttl_seconds: float | None = None,
    ) -> str:
        """Store a deep copy of value with an expiration timestamp and return cache key."""
        key = self._make_key(prompt, model)
        ttl = self.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        self._store[key] = {
            "value": copy.deepcopy(value),
            "expires_at": self._clock() + ttl,
        }
        return key

    def stats(self) -> dict[str, Any]:
        """Return hits, misses, expirations, hit_rate, and current entry count."""
        total = self.hits + self.misses
        hit_rate = round(self.hits / total, 4) if total > 0 else 0.0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "expirations": self.expirations,
            "hit_rate": hit_rate,
            "size": len(self._store),
        }


if __name__ == "__main__":
    now = [100.0]
    cache = ResponseCache(ttl_seconds=60.0, clock=lambda: now[0])
    cache.set("Can I get a refund?", "fast-8b", {"policy_id": "POL-REFUND-01"})
    assert cache.get("  can   i GET a refund?  ", "fast-8b") == {"policy_id": "POL-REFUND-01"}
    assert cache.get("Can I get a refund?", "reasoning-70b") is None
    now[0] += 61.0
    assert cache.get("Can I get a refund?", "fast-8b") is None
    print("Stats:", cache.stats())
