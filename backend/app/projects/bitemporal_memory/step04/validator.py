def validate(namespace):
    intervals_overlap = namespace.get("intervals_overlap")
    detect_contradictions = namespace.get("detect_contradictions")
    BiTemporalStore = namespace.get("BiTemporalStore")

    assert callable(intervals_overlap), "Define function 'intervals_overlap'."
    assert callable(detect_contradictions), "Define function 'detect_contradictions'."
    assert BiTemporalStore is not None, "Define class 'BiTemporalStore'."

    try:
        # Half-open boundary checks
        assert intervals_overlap("2025-01-01T00:00:00Z", "2025-05-01T00:00:00Z", "2025-05-01T00:00:00Z", None) is False, (
            "Adjacent half-open intervals [T1, T2) and [T2, inf) must NOT overlap."
        )
        assert intervals_overlap("2025-01-01T00:00:00Z", None, "2025-05-01T00:00:00Z", None) is True

        store = BiTemporalStore()

        # Functional forward supersession
        c_fwd = detect_contradictions(
            store,
            {
                "subject": "Alice Chen",
                "predicate": "office_city",
                "object": "Seattle",
                "valid_at": "2025-07-01T00:00:00Z",
                "ingested_at": "2025-07-01T09:00:00Z",
            },
        )
        assert len(c_fwd) == 1 and c_fwd[0]["object"] == "San Francisco"
        assert c_fwd[0]["conflict_type"] == "chronological_supersession"

        # Functional retroactive overlap (backdated before 2025-06-05 AI Agents move)
        c_retro = detect_contradictions(
            store,
            {
                "subject": "Bob Patel",
                "predicate": "team",
                "object": "Security",
                "valid_at": "2025-04-01T00:00:00Z",
                "ingested_at": "2025-07-20T14:00:00Z",
            },
        )
        objs_retro = {c["object"]: c["conflict_type"] for c in c_retro}
        assert "Platform" in objs_retro and objs_retro["Platform"] == "chronological_supersession"
        assert "AI Agents" in objs_retro and objs_retro["AI Agents"] == "retroactive_overlap"

        # Exact timestamp correction
        c_exact = detect_contradictions(
            store,
            {
                "subject": "Dan Rivera",
                "predicate": "office_city",
                "object": "Austin",
                "valid_at": "2025-02-20T00:00:00Z",
                "ingested_at": "2025-08-05T10:30:00Z",
            },
        )
        assert len(c_exact) == 1 and c_exact[0]["object"] == "New York"
        assert c_exact[0]["conflict_type"] == "exact_timestamp_correction"

        # Multi-valued skill addition must produce zero contradictions
        c_multi = detect_contradictions(
            store,
            {
                "subject": "Alice Chen",
                "predicate": "has_skill",
                "object": "Rust",
                "valid_at": "2025-10-15T00:00:00Z",
                "ingested_at": "2025-10-15T10:00:00Z",
            },
        )
        assert c_multi == [], f"Multi-valued predicate must not conflict across distinct objects, got {c_multi}."

        # Multi-valued retraction target
        c_retract = detect_contradictions(
            store,
            {
                "subject": "Bob Patel",
                "predicate": "works_on",
                "object": "Project Atlas",
                "valid_at": "2025-09-01T00:00:00Z",
                "ingested_at": "2025-09-01T09:00:00Z",
                "action": "retract",
            },
        )
        assert len(c_retract) == 1 and c_retract[0]["conflict_type"] == "retraction_target"
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Contradiction detection validation failed: {exc}") from exc

    return "Step 4 complete! Temporal interval overlap and contradiction detector verified."
