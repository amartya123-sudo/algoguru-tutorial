def validate(namespace):
    rerank_passages = namespace.get("rerank_passages")
    assert callable(rerank_passages), "Define 'rerank_passages'."
    try:
        cands = [
            {
                "doc_id": "d1",
                "chunk_id": "c1",
                "section": "Billing Overview",
                "text": "General latency guidance applies to proxies.",
                "rrf_score": 0.032,
            },
            {
                "doc_id": "d2",
                "chunk_id": "c2",
                "section": "JWKS Rotation",
                "text": "During JWKS rotation leeway prevents token errors.",
                "rrf_score": 0.028,
            },
        ]
        out = rerank_passages("JWKS rotation leeway", cands, top_k=2)
        assert len(out) == 2
        assert out[0]["chunk_id"] == "c2", (
            "Cross-feature reranker must promote c2 (full keyword coverage, phrase, section match) over c1."
        )
        assert out[0]["rank"] == 1 and out[0]["rerank_score"] > out[1]["rerank_score"]
        assert rerank_passages("anything", [], top_k=3) == [], "Empty candidates must return []."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Passage reranker validation failed: {exc}") from exc
    return "Excellent! Cross-feature passage reranking sharpens top-k candidate precision."
