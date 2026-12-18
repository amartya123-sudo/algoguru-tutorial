import json


def validate(namespace):
    BiTemporalStore = namespace.get("BiTemporalStore")
    ingest_with_chronological_repair = namespace.get("ingest_with_chronological_repair")
    query_memory_as_of = namespace.get("query_memory_as_of")
    data_dir = namespace.get("DATA_DIR")

    assert BiTemporalStore is not None, "Define class 'BiTemporalStore'."
    assert callable(ingest_with_chronological_repair), "Define function 'ingest_with_chronological_repair'."
    assert callable(query_memory_as_of), "Define function 'query_memory_as_of'."

    try:
        store = BiTemporalStore()
        for ep in json.loads((data_dir / "memory_episodes.json").read_text(encoding="utf-8")):
            ingest_with_chronological_repair(store, ep)

        # Dual-axis queries spanning current, valid_at_historical, and system_belief_audit
        eval_cases = [
            # (entity, predicate, valid_time, system_time, expected_objects)
            ("Alice Chen", "office_city", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z", {"San Francisco"}),
            ("Alice Chen", "office_city", "2025-03-01T00:00:00Z", "2025-11-01T00:00:00Z", {"New York"}),
            ("Alice Chen", "works_on", "2025-04-01T00:00:00Z", "2025-11-01T00:00:00Z", {"Project Atlas", "Project Helios"}),
            ("Alice Chen", "works_on", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z", {"Project Helios", "Project Sentinel"}),
            ("Bob Patel", "team", "2025-05-01T00:00:00Z", "2025-07-01T00:00:00Z", {"Platform"}),
            ("Bob Patel", "team", "2025-05-01T00:00:00Z", "2025-11-01T00:00:00Z", {"Security"}),
            ("Bob Patel", "team", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z", {"AI Agents"}),
            ("Bob Patel", "office_city", "2025-04-01T00:00:00Z", "2025-08-01T00:00:00Z", {"Austin"}),
            ("Bob Patel", "office_city", "2025-04-01T00:00:00Z", "2025-11-01T00:00:00Z", {"Seattle"}),
            ("Bob Patel", "office_city", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z", {"San Francisco"}),
            ("Dan Rivera", "office_city", "2025-05-01T00:00:00Z", "2025-06-01T00:00:00Z", {"New York"}),
            ("Dan Rivera", "office_city", "2025-05-01T00:00:00Z", "2025-09-01T00:00:00Z", {"Austin"}),
            ("Acme Corp", "subscription_plan", "2024-12-01T00:00:00Z", "2025-11-01T00:00:00Z", {"Pilot"}),
            ("Acme Corp", "subscription_plan", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z", {"Enterprise"}),
        ]

        for entity, pred, vt, st, expected in eval_cases:
            hits = query_memory_as_of(store, entity, valid_time=vt, system_time=st, predicate=pred)
            actual = {h["object"] for h in hits}
            assert actual == expected, (
                f"query_memory_as_of({entity!r}, vt={vt}, st={st}, pred={pred!r}) "
                f"expected {sorted(expected)}, got {sorted(actual)}."
            )

        # Verify alias resolution on entity parameter
        alias_hits = query_memory_as_of(store, "Alice", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z", predicate="office_city")
        assert {h["object"] for h in alias_hits} == {"San Francisco"}
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Dual-axis time-travel validation failed: {exc}") from exc

    return "Step 7 complete! Dual-axis valid_at & system_time (as_of) time-travel queries verified."
