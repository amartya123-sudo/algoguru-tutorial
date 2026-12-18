def validate(namespace):
    BiTemporalStore = namespace.get("BiTemporalStore")
    upsert_with_supersession = namespace.get("upsert_with_supersession")

    assert BiTemporalStore is not None, "Define class 'BiTemporalStore'."
    assert callable(upsert_with_supersession), "Define function 'upsert_with_supersession'."

    try:
        store = BiTemporalStore()
        logs_before = len(store.get_supersession_log())

        # 1. Functional supersession preserves prior row and logs audit entry
        res = upsert_with_supersession(
            store,
            {
                "id": "ep-013:f1",
                "episode_id": "ep-013",
                "subject": "Acme Corp",
                "predicate": "subscription_plan",
                "object": "Enterprise",
                "valid_at": "2025-07-01T00:00:00Z",
                "ingested_at": "2025-07-01T09:00:00Z",
            },
        )
        assert res["status"] == "inserted"
        assert "ep-007:f1" in res["superseded_edge_ids"]

        all_plans = store.get_edges(subject="Acme Corp", predicate="subscription_plan", include_inactive=True)
        by_id = {e["id"]: e for e in all_plans}
        assert len(all_plans) == 3, "Non-destructive supersession must retain Pilot/Starter/Pro/Enterprise rows without DELETE."
        assert by_id["ep-007:f1"]["invalid_at"] == "2025-07-01T00:00:00Z"
        assert by_id["ep-007:f1"]["superseded_by"] == "ep-013:f1"
        assert by_id["ep-013:f1"]["invalid_at"] is None

        active_plans = store.get_edges(subject="Acme Corp", predicate="subscription_plan", include_inactive=False)
        assert [e["object"] for e in active_plans] == ["Enterprise"]

        logs_after = store.get_supersession_log()
        assert len(logs_after) == logs_before + 1
        assert logs_after[-1]["old_edge_id"] == "ep-007:f1" and logs_after[-1]["new_edge_id"] == "ep-013:f1"

        # 2. Idempotent repeat does not duplicate edge
        noop = upsert_with_supersession(
            store,
            {
                "id": "ep-dup:f1",
                "episode_id": "ep-dup",
                "subject": "Acme Corp",
                "predicate": "subscription_plan",
                "object": "Enterprise",
                "valid_at": "2025-07-05T00:00:00Z",
                "ingested_at": "2025-07-05T09:00:00Z",
            },
        )
        assert noop["status"] == "noop"

        # 3. Multi-valued addition keeps siblings active
        upsert_with_supersession(
            store,
            {
                "id": "ep-019:f3",
                "episode_id": "ep-019",
                "subject": "Alice Chen",
                "predicate": "has_skill",
                "object": "Rust",
                "valid_at": "2025-10-15T00:00:00Z",
                "ingested_at": "2025-10-15T10:00:00Z",
            },
        )
        skills = {e["object"] for e in store.get_edges(subject="Alice Chen", predicate="has_skill", include_inactive=False)}
        assert skills == {"Python", "SQL", "Graphiti", "Rust"}

        # 4. Multi-valued retraction closes only matching edge
        ret = upsert_with_supersession(
            store,
            {
                "id": "ep-017:f4",
                "episode_id": "ep-017",
                "subject": "Bob Patel",
                "predicate": "works_on",
                "object": "Project Atlas",
                "valid_at": "2025-09-01T00:00:00Z",
                "ingested_at": "2025-09-01T09:00:00Z",
                "action": "retract",
            },
        )
        assert ret["status"] == "retracted"
        active_bob_proj = {e["object"] for e in store.get_edges(subject="Bob Patel", predicate="works_on", include_inactive=False)}
        assert active_bob_proj == {"Project Helios"}
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Non-destructive supersession validation failed: {exc}") from exc

    return "Step 5 complete! Non-destructive invalidation and supersession audit logs verified."
