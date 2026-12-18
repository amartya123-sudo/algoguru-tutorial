import json
import math


def validate(namespace):
    compute_recall_at_k = namespace.get("compute_recall_at_k")
    compute_mrr_at_k = namespace.get("compute_mrr_at_k")
    compute_ndcg_at_k = namespace.get("compute_ndcg_at_k")
    evaluate_retrieval = namespace.get("evaluate_retrieval")
    data_dir = namespace.get("DATA_DIR")

    for fn_name, fn in (
        ("compute_recall_at_k", compute_recall_at_k),
        ("compute_mrr_at_k", compute_mrr_at_k),
        ("compute_ndcg_at_k", compute_ndcg_at_k),
        ("evaluate_retrieval", evaluate_retrieval),
    ):
        assert callable(fn), f"Define function '{fn_name}'."

    try:
        # Unit checks with duplicate doc_ids in retrieved list
        assert abs(compute_recall_at_k(["a", "a", "b"], {"a", "c"}, k=3) - 0.5) < 1e-6
        assert abs(compute_mrr_at_k(["x", "a", "b"], {"a", "b"}, k=3) - 0.5) < 1e-6
        assert compute_mrr_at_k(["x", "y"], {"a"}, k=2) == 0.0

        # Duplicate relevant doc must NOT inflate nDCG > 1.0
        ndcg_dup = compute_ndcg_at_k(["a", "a", "b"], {"a", "b"}, k=3)
        expected_ndcg = (1.0 / math.log2(2) + 1.0 / math.log2(4)) / (
            1.0 / math.log2(2) + 1.0 / math.log2(3)
        )
        assert abs(ndcg_dup - expected_ndcg) < 1e-5, (
            f"Expected novelty-aware nDCG={expected_ndcg:.5f}, got {ndcg_dup:.5f}"
        )
        assert 0.0 <= ndcg_dup <= 1.0

        # Verify eval_queries.json integration
        eval_queries = json.loads((data_dir / "eval_queries.json").read_text(encoding="utf-8"))
        assert len(eval_queries) >= 8, "Expected at least 8 queries in eval_queries.json."

        def oracle_retriever(query, category_filter, k):
            for item in eval_queries:
                if item["query"] == query:
                    return [{"doc_id": d} for d in item["relevant_doc_ids"][:k]]
            return []

        report = evaluate_retrieval(eval_queries, oracle_retriever, k=5)
        assert report["num_queries"] == len(eval_queries)
        assert report["recall_at_k"] == 1.0
        assert report["mrr_at_k"] == 1.0
        assert report["ndcg_at_k"] == 1.0
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Retrieval evaluation validation failed: {exc}") from exc
    return "Awesome! Recall@k, MRR, and nDCG@k evaluation metrics are mathematically accurate."
