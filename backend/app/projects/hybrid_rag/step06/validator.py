def validate(namespace):
    reciprocal_rank_fusion = namespace.get("reciprocal_rank_fusion")
    assert callable(reciprocal_rank_fusion), "Define 'reciprocal_rank_fusion'."
    try:
        list_a = [
            {"doc_id": "d1", "chunk_id": "c1", "text": "only in bm25"},
            {"doc_id": "d2", "chunk_id": "c2", "text": "consensus hit"},
        ]
        list_b = [
            {"doc_id": "d3", "chunk_id": "c3", "text": "only in dense"},
            {"doc_id": "d2", "chunk_id": "c2", "text": "consensus hit"},
        ]
        fused = reciprocal_rank_fusion([list_a, list_b], k=60, top_k=3)
        assert len(fused) == 3, "Expected top_k=3 fused results."
        assert fused[0]["chunk_id"] == "c2", (
            "Consensus hit c2 (rank 2 in both lists) must outrank single-list rank 1 hits."
        )
        expected_c2 = round(1.0 / 62.0 + 1.0 / 62.0, 8)
        assert abs(fused[0]["rrf_score"] - expected_c2) < 1e-6, (
            f"Expected c2 rrf_score={expected_c2}, got {fused[0]['rrf_score']}"
        )
        assert fused[0]["sources_count"] == 2 and fused[0]["rank"] == 1

        # Tie-breaking on c1 vs c3 (both 1/61, 1 source -> sorted by chunk_id)
        assert [f["chunk_id"] for f in fused[1:]] == ["c1", "c3"], (
            "Tie-breaking must sort deterministically by chunk_id."
        )
        assert reciprocal_rank_fusion([[], []], k=60) == [], "Empty input lists must return []."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"RRF validation failed: {exc}") from exc
    return "Great work! Reciprocal Rank Fusion merges heterogeneous ranks cleanly."
