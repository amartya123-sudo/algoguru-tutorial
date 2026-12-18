def validate(namespace):
    BM25Index = namespace.get("BM25Index")
    DenseVectorIndex = namespace.get("DenseVectorIndex")
    filter_chunks_by_metadata = namespace.get("filter_chunks_by_metadata")
    filter_and_collect_candidates = namespace.get("filter_and_collect_candidates")
    assert callable(filter_chunks_by_metadata), "Define 'filter_chunks_by_metadata'."
    assert callable(filter_and_collect_candidates), "Define 'filter_and_collect_candidates'."
    try:
        # Build corpus where 'billing' dominates global top-2 for 'latency fallback'
        chunks = [
            {"doc_id": "bill1", "chunk_id": "b1", "category": "billing", "section": "Alerts", "text": "latency fallback latency fallback latency"},
            {"doc_id": "bill2", "chunk_id": "b2", "category": "billing", "section": "Alerts", "text": "latency fallback overage metering latency"},
            {"doc_id": "inc1", "chunk_id": "i1", "category": "incident", "section": "Circuit Breaker", "text": "circuit breaker triggers lexical fallback above 120ms latency"},
            {"doc_id": "inc2", "chunk_id": "i2", "category": "incident", "section": "Summary", "text": "November outage burned error budget"},
        ]
        bm25 = BM25Index().fit(chunks)
        dense = DenseVectorIndex(n_components=3, random_state=42).fit(chunks)

        # If post-filtering top-2 global hits, incident would return 0 hits!
        # Pre-filtering guarantees eligible incident hits are collected.
        res = filter_and_collect_candidates(
            "latency fallback",
            chunks,
            bm25,
            dense,
            category="INCIDENT",  # case-insensitive test
            candidate_k=2,
        )
        assert res["filtered_count"] == 2, f"Expected 2 incident chunks, got {res['filtered_count']}"
        assert len(res["bm25_results"]) >= 1 and res["bm25_results"][0]["chunk_id"] == "i1", (
            "Pre-filtering must return incident chunk i1 even when billing chunks score higher globally."
        )
        assert all(item["category"] == "incident" for item in res["bm25_results"] + res["dense_results"]), (
            "All returned candidates must satisfy the category pre-filter."
        )

        # doc_ids filter
        doc_res = filter_and_collect_candidates(
            "latency fallback",
            chunks,
            bm25,
            dense,
            doc_ids={"bill2"},
            candidate_k=2,
        )
        assert doc_res["filtered_count"] == 1
        assert [r["doc_id"] for r in doc_res["dense_results"]] == ["bill2"]

        # Nonexistent category returns empty cleanly
        empty_res = filter_and_collect_candidates("latency", chunks, bm25, dense, category="unknown")
        assert empty_res["filtered_count"] == 0 and empty_res["bm25_results"] == [] and empty_res["dense_results"] == []
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Metadata pre-filter validation failed: {exc}") from exc
    return "Nice! Pre-filtering before retrieval avoids post-filter recall collapse cleanly."
