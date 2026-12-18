import json


def validate(namespace):
    BiTemporalStore = namespace.get("BiTemporalStore")
    ingest_with_chronological_repair = namespace.get("ingest_with_chronological_repair")
    traverse_graph_neighborhood = namespace.get("traverse_graph_neighborhood")
    data_dir = namespace.get("DATA_DIR")

    assert BiTemporalStore is not None, "Define class 'BiTemporalStore'."
    assert callable(ingest_with_chronological_repair), "Define function 'ingest_with_chronological_repair'."
    assert callable(traverse_graph_neighborhood), "Define function 'traverse_graph_neighborhood'."

    try:
        store = BiTemporalStore()
        for ep in json.loads((data_dir / "memory_episodes.json").read_text(encoding="utf-8")):
            ingest_with_chronological_repair(store, ep)

        curr = traverse_graph_neighborhood(
            store,
            "Alice",
            valid_time="2025-11-01T00:00:00Z",
            system_time="2025-11-01T00:00:00Z",
            max_hops=2,
            hop_decay=0.6,
        )
        assert curr["seed"] == "Alice Chen"
        assert curr["superseded_excluded"] >= 10, "Superseded/retracted edges must be excluded from active subgraph."

        curr_triples = {(e["subject"], e["predicate"], e["object"]): e for e in curr["edges"]}
        assert ("Alice Chen", "office_city", "San Francisco") in curr_triples
        assert ("Alice Chen", "office_city", "New York") not in curr_triples, "Stale NYC edge leaked into current subgraph!"
        assert ("Alice Chen", "works_on", "Project Atlas") not in curr_triples, "Retracted Atlas edge leaked!"
        assert ("Bob Patel", "reports_to", "Alice Chen") in curr_triples, "Incoming edge Bob->Alice must appear at hop 1."
        assert ("Bob Patel", "team", "AI Agents") in curr_triples, "2-hop edge from Bob must appear."
        assert ("Bob Patel", "team", "Platform") not in curr_triples, "Superseded 2-hop Platform edge leaked!"

        hop1 = [e["score"] for e in curr["edges"] if e["hop"] == 1]
        hop2 = [e["score"] for e in curr["edges"] if e["hop"] == 2]
        assert hop1 and hop2 and min(hop1) > 0 and max(hop1) > max(hop2), "Hop decay must weight 1-hop above 2-hop."

        # Recency check at same hop: Alice's recent role Principal Architect (Sep 1) outscores older Graphiti skill (Mar 15)
        role_score = curr_triples[("Alice Chen", "role", "Principal Architect")]["score"]
        skill_score = curr_triples[("Alice Chen", "has_skill", "Graphiti")]["score"]
        assert role_score > skill_score, f"More recent hop-1 edge ({role_score}) must outscore older hop-1 edge ({skill_score})."

        # Historical subgraph at 2025-03-01 includes New York and Project Atlas, not San Francisco
        hist = traverse_graph_neighborhood(
            store,
            "Alice Chen",
            valid_time="2025-03-01T00:00:00Z",
            system_time="2025-11-01T00:00:00Z",
            max_hops=1,
        )
        hist_triples = {(e["subject"], e["predicate"], e["object"]) for e in hist["edges"]}
        assert ("Alice Chen", "office_city", "New York") in hist_triples
        assert ("Alice Chen", "works_on", "Project Atlas") in hist_triples
        assert ("Alice Chen", "office_city", "San Francisco") not in hist_triples
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Graph neighborhood traversal validation failed: {exc}") from exc

    return "Step 8 complete! Hop-decayed and recency-weighted active subgraph traversal verified."
