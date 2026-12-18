def validate(namespace):
    assemble_cited_context = namespace.get("assemble_cited_context")
    assert callable(assemble_cited_context), "Define 'assemble_cited_context'."
    try:
        chunks = [
            {"doc_id": "auth", "chunk_id": "c1", "section": "Signing", "page": 1, "text": "one two three four five six seven eight"},
            {"doc_id": "auth", "chunk_id": "c1", "section": "Signing", "page": 1, "text": "one two three four five six seven eight"},
            {"doc_id": "vec", "chunk_id": "c2", "section": "HNSW", "page": 1, "text": "alpha beta gamma delta epsilon zeta eta theta"},
            {"doc_id": "bill", "chunk_id": "c3", "section": "Quotas", "page": 1, "text": "word " * 40},
        ]
        res = assemble_cited_context(chunks, max_words=25)
        assert isinstance(res, dict), "assemble_cited_context must return a dict."
        assert len(res["citations"]) == 2, f"Expected 2 unique citations fitting budget, got {len(res['citations'])}"
        assert res["context"].count("[auth#c1]") == 1, "Duplicate chunk_id must be deduplicated."
        assert "[vec#c2]" in res["context"], "Second citation must be present."
        assert "[bill#c3]" not in res["context"], "Over-budget third chunk must be dropped."
        assert len(res["context"].split()) <= 25 and res["used_words"] <= 25, (
            "Assembled context word count must stay strictly within max_words."
        )
        assert res["dropped_count"] == 1, f"Expected dropped_count=1 unique chunk dropped, got {res['dropped_count']}"
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Citation assembler validation failed: {exc}") from exc
    return "Spot on! Token-budgeted deduplication and [doc_id#chunk_id] citations work cleanly."
