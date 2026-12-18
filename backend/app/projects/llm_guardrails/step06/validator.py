def validate(namespace):
    normalize_prompt = namespace.get("normalize_prompt")
    ResponseCache = namespace.get("ResponseCache")
    assert callable(normalize_prompt), "Define 'normalize_prompt'."
    assert ResponseCache is not None, "Define 'ResponseCache'."
    try:
        assert normalize_prompt("  Hello   WORLD \n ") == "hello world", "normalize_prompt must lowercase and collapse whitespace."

        now = [1000.0]
        cache = ResponseCache(ttl_seconds=30.0, clock=lambda: now[0])
        assert cache.get("Refund request", "fast-8b") is None, "Initial lookup must miss."

        cache.set("Refund request", "fast-8b", {"policy_id": "POL-REFUND-01"})
        hit = cache.get("  refund   REQUEST ", "fast-8b")
        assert hit == {"policy_id": "POL-REFUND-01"}, "Normalized prompt with same model must hit cache."
        assert cache.get("Refund request", "reasoning-70b") is None, "Different model key must miss cache."

        now[0] += 31.0
        assert cache.get("Refund request", "fast-8b") is None, "Expired entry must miss and be evicted."

        stats = cache.stats()
        assert stats.get("hits") == 1, f"Expected hits=1, got {stats.get('hits')}."
        assert stats.get("misses") == 3, f"Expected misses=3, got {stats.get('misses')}."
        assert stats.get("expirations") == 1, f"Expected expirations=1, got {stats.get('expirations')}."
        assert abs(float(stats.get("hit_rate", -1)) - 0.25) < 1e-6, "Expected hit_rate=0.25."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Response cache validation failed: {exc}") from exc
    return "Great! Normalized prompt caching, model keying, and TTL expiry verified."
