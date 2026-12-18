import json


def validate(namespace):
    HybridRAGEngine = namespace.get("HybridRAGEngine")
    data_dir = namespace.get("DATA_DIR")
    assert HybridRAGEngine is not None, "Define class 'HybridRAGEngine'."
    try:
        engine = HybridRAGEngine()
        stats = engine.index_corpus(data_dir)
        assert stats.get("documents", 0) >= 7, "index_corpus must index Markdown docs and PDF pages."
        assert stats.get("chunks", 0) >= 15, "index_corpus must build chunked passages."

        ans = engine.answer_query(
            "kid k-2026-q4 900",
            category_filter="security",
            top_k=3,
            max_words=150,
        )
        assert len(ans.get("citations", [])) >= 1, "answer_query must return citations."
        assert ans["citations"][0]["doc_id"] == "auth_architecture", (
            f"Expected top citation from auth_architecture, got {ans['citations'][0]}"
        )
        assert "[auth_architecture#" in ans.get("context", ""), (
            "answer_query context must format citations as [doc_id#chunk_id]."
        )
        assert ans.get("used_words", 9999) <= 150, "answer_query must obey max_words budget."

        eval_queries = json.loads((data_dir / "eval_queries.json").read_text(encoding="utf-8"))
        report = engine.benchmark(eval_queries, k=5)

        for mode in ("bm25", "dense", "hybrid"):
            assert mode in report, f"Benchmark report missing '{mode}' baseline."
            assert report[mode]["ndcg_at_k"] > 0.0, f"{mode} nDCG@5 must be positive."

        assert report["hybrid_beats_bm25_ndcg"] is True, (
            f"Expected hybrid nDCG ({report['hybrid']['ndcg_at_k']}) > bm25 nDCG ({report['bm25']['ndcg_at_k']})."
        )
        assert report["hybrid_beats_dense_ndcg"] is True, (
            f"Expected hybrid nDCG ({report['hybrid']['ndcg_at_k']}) > dense nDCG ({report['dense']['ndcg_at_k']})."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"HybridRAGEngine validation failed: {exc}") from exc
    return "Congratulations! Your Hybrid RRF + Reranking RAG Engine outperforms both single-retriever baselines."
