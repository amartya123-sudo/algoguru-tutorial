def validate(namespace):
    tokenize = namespace.get("tokenize")
    BM25Index = namespace.get("BM25Index")
    assert callable(tokenize), "Define 'tokenize'."
    assert BM25Index is not None, "Define class 'BM25Index'."
    try:
        tokens = tokenize("ERR_TOKEN_SKEW_401 with leeway=30")
        assert "err_token_skew_401" in tokens and "30" in tokens, (
            "tokenize must lowercase and preserve alphanumeric/underscore identifiers."
        )

        chunks = [
            {"doc_id": "d1", "chunk_id": "c1", "section": "Auth", "text": "system gateway token ERR_TOKEN_SKEW_401"},
            {"doc_id": "d2", "chunk_id": "c2", "section": "Auth", "text": "system gateway token " + " ".join(["padding"] * 30)},
            {"doc_id": "d3", "chunk_id": "c3", "section": "Search", "text": "system gateway " + " ".join(["token"] * 10)},
        ]
        bm25 = BM25Index(k1=1.5, b=0.75).fit(chunks)

        # Rare term IDF > common term IDF
        assert bm25.idf["err_token_skew_401"] > bm25.idf["system"], (
            "Rare terms must receive strictly higher IDF than ubiquitous terms."
        )

        # Length normalization: c1 (short) > c2 (long padded) for query 'token'
        res_len = bm25.search("token", top_k=3)
        scores_by_id = {r["chunk_id"]: r["score"] for r in res_len}
        assert scores_by_id["c1"] > scores_by_id["c2"], (
            "Length normalization (b=0.75) must favor concise c1 over padded c2 with identical TF."
        )

        # TF saturation: c3 has 10x 'token' vs c1 has 1x 'token', must NOT be 10x score
        assert scores_by_id["c3"] < 3.0 * scores_by_id["c1"], (
            "BM25 TF saturation (k1=1.5) must keep 10x term frequency far below 3x score."
        )

        # Exact rare identifier query
        rare_hits = bm25.search("ERR_TOKEN_SKEW_401", top_k=3)
        assert len(rare_hits) == 1 and rare_hits[0]["chunk_id"] == "c1", (
            "Exact rare code query must match only c1."
        )

        # No-match query
        assert bm25.search("nonexistent_token_xyz", top_k=3) == [], (
            "Unmatched queries must return an empty list."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"BM25 validation failed: {exc}") from exc
    return "Spot on! Scratch BM25 IDF, saturation, and length normalization work accurately."
