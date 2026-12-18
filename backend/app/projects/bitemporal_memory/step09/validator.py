import json


def validate(namespace):
    BiTemporalStore = namespace.get("BiTemporalStore")
    ingest_with_chronological_repair = namespace.get("ingest_with_chronological_repair")
    HybridTemporalRetriever = namespace.get("HybridTemporalRetriever")
    data_dir = namespace.get("DATA_DIR")

    assert BiTemporalStore is not None, "Define class 'BiTemporalStore'."
    assert callable(ingest_with_chronological_repair), "Define function 'ingest_with_chronological_repair'."
    assert HybridTemporalRetriever is not None, "Define class 'HybridTemporalRetriever'."

    try:
        store = BiTemporalStore()
        for ep in json.loads((data_dir / "memory_episodes.json").read_text(encoding="utf-8")):
            ingest_with_chronological_repair(store, ep)

        retriever = HybridTemporalRetriever(store)

        # Trap 1: Distractor NYC keyword must NOT leak stale New York office
        h1 = retriever.retrieve("Where is Alice Chen office city now NYC?", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z", top_k=3)
        assert h1 and h1[0]["object"] == "San Francisco", f"Expected San Francisco top-1, got {h1}"
        assert all(h["object"] != "New York" for h in h1), "Stale New York fact leaked into hybrid retrieval!"
        assert retriever.last_audit.get("rejected_superseded_count", 0) >= 10

        # Trap 2: Distractor Platform/SecOps must NOT leak into current Bob Patel team
        h2 = retriever.retrieve("Which team is Bob Patel on after Platform and SecOps?", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z", top_k=3)
        assert h2 and h2[0]["object"] == "AI Agents", f"Expected AI Agents top-1, got {h2}"
        assert all(h["object"] not in {"Platform", "Security"} for h in h2)

        # Trap 3: Distractor Starter/Pro must NOT leak into current Acme Corp plan
        h3 = retriever.retrieve("What subscription plan does Acme Corp have after Starter and Pro?", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z", top_k=3)
        assert h3 and h3[0]["object"] == "Enterprise", f"Expected Enterprise top-1, got {h3}"
        assert all(h["object"] not in {"Pilot", "Starter", "Pro"} for h in h3)

        # Trap 4: Retracted Project Atlas must NOT leak into Alice's active projects
        h4 = retriever.retrieve("What projects does Alice Chen work on besides Atlas?", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z", top_k=5)
        alice_projs = {h["object"] for h in h4 if h["subject"] == "Alice Chen" and h["predicate"] == "works_on"}
        assert {"Project Helios", "Project Sentinel"}.issubset(alice_projs), f"Expected Helios & Sentinel, got {alice_projs}"
        assert all(h["object"] != "Project Atlas" for h in h4), "Retracted Project Atlas leaked!"

        # Time-travel retrieval at valid_time = 2025-03-01 returns New York for Alice Chen
        h_hist = retriever.retrieve("Where is Alice Chen office city?", "2025-03-01T00:00:00Z", "2025-11-01T00:00:00Z", top_k=3)
        assert h_hist and h_hist[0]["object"] == "New York", f"Expected New York top-1 historically, got {h_hist}"
        assert all(
            h["object"] != "San Francisco" for h in h_hist if h["subject"] == "Alice Chen"
        ), f"Future San Francisco edge for Alice Chen leaked into 2025-03-01 query: {h_hist}"
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Hybrid temporal retriever validation failed: {exc}") from exc

    return "Step 9 complete! Hybrid BM25 + active bi-temporal graph retrieval verified with 0% stale leakage."
