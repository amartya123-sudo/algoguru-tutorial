import json


def validate(namespace):
    canonicalize_entity = namespace.get("canonicalize_entity")
    extract_facts_from_episode = namespace.get("extract_facts_from_episode")
    extract_facts_from_episodes = namespace.get("extract_facts_from_episodes")
    data_dir = namespace.get("DATA_DIR")

    assert callable(canonicalize_entity), "Define function 'canonicalize_entity'."
    assert callable(extract_facts_from_episode), "Define function 'extract_facts_from_episode'."

    try:
        assert canonicalize_entity("NYC") == "New York", "Alias 'NYC' must map to 'New York'."
        assert canonicalize_entity("sf") == "San Francisco", "Alias 'sf' must map to 'San Francisco'."
        assert canonicalize_entity("Alice") == "Alice Chen", "Alias 'Alice' must map to 'Alice Chen'."
        assert canonicalize_entity("Acme Corp.") == "Acme Corp", "Alias 'Acme Corp.' must map to 'Acme Corp'."

        ep = {
            "id": "ep-test",
            "source": "hr_feed",
            "valid_at": "2025-05-01T00:00:00Z",
            "ingested_at": "2025-05-01T12:00:00Z",
            "text": "Audit backfill: Alice works in NYC. Bob left Atlas. Acme upgraded to Enterprise plan.",
        }
        facts = extract_facts_from_episode(ep)
        assert len(facts) == 3, f"Expected 3 extracted facts, got {len(facts)}."
        assert (facts[0].subject, facts[0].predicate, facts[0].object) == ("Alice Chen", "office_city", "New York")
        assert (facts[1].subject, facts[1].predicate, facts[1].object, facts[1].action) == (
            "Bob Patel",
            "works_on",
            "Project Atlas",
            "retract",
        )
        assert (facts[2].subject, facts[2].predicate, facts[2].object) == ("Acme Corp", "subscription_plan", "Enterprise")

        episodes = json.loads((data_dir / "memory_episodes.json").read_text(encoding="utf-8"))
        if callable(extract_facts_from_episodes):
            all_facts = extract_facts_from_episodes(episodes)
        else:
            all_facts = [f for e in episodes for f in extract_facts_from_episode(e)]
        assert len(all_facts) >= 40, f"Expected >= 40 facts from memory_episodes.json, got {len(all_facts)}."
        assert all(f.valid_at and f.ingested_at and f.episode_id for f in all_facts)
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Triple extraction validation failed: {exc}") from exc

    return "Step 2 complete! Deterministic episode triple & alias extraction verified."
