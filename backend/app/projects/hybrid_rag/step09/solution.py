import json
import math
from pathlib import Path
from typing import Any, Callable


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/hybrid_rag"),
        Path("tutorials/hybrid_rag/data"),
        Path("data"),
        Path("/app/app/project_data/hybrid_rag"),
    ):
        if (candidate / "eval_queries.json").exists():
            return candidate
    if "__file__" in globals():
        return Path(__file__).resolve().parent.parent / "data"
    return Path("/app/app/project_data/hybrid_rag")


DATA_DIR = resolve_data_dir()


def compute_recall_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Fraction of relevant_doc_ids appearing in retrieved_doc_ids[:k]."""
    if not relevant_doc_ids:
        return 1.0
    if k <= 0:
        return 0.0
    top_k_docs = set(retrieved_doc_ids[:k])
    return len(top_k_docs & relevant_doc_ids) / len(relevant_doc_ids)


def compute_mrr_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Reciprocal rank (1 / rank) of the first relevant doc within top k, else 0.0."""
    if not relevant_doc_ids or k <= 0:
        return 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Novelty-aware binary nDCG@k so duplicate chunks of a doc never inflate score > 1.0."""
    if not relevant_doc_ids:
        return 1.0
    if k <= 0:
        return 0.0

    dcg = 0.0
    seen_rel: set[str] = set()
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids and doc_id not in seen_rel:
            seen_rel.add(doc_id)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_doc_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def evaluate_retrieval(
    eval_queries: list[dict[str, Any]],
    retrieve_fn: Callable[[str, str | None, int], list[dict[str, Any]]],
    k: int = 5,
) -> dict[str, Any]:
    """Run retrieve_fn(query, category_filter, k) over eval_queries and aggregate metrics."""
    per_query: list[dict[str, Any]] = []
    total_recall = 0.0
    total_mrr = 0.0
    total_ndcg = 0.0

    for item in eval_queries:
        query = item["query"]
        category_filter = item.get("category_filter")
        relevant = set(item.get("relevant_doc_ids", []))
        hits = retrieve_fn(query, category_filter, k)
        retrieved_docs = [str(h["doc_id"]) for h in hits]

        rec = compute_recall_at_k(retrieved_docs, relevant, k)
        mrr = compute_mrr_at_k(retrieved_docs, relevant, k)
        ndcg = compute_ndcg_at_k(retrieved_docs, relevant, k)

        total_recall += rec
        total_mrr += mrr
        total_ndcg += ndcg

        per_query.append(
            {
                "query_id": item.get("query_id", query),
                "recall_at_k": round(rec, 4),
                "mrr_at_k": round(mrr, 4),
                "ndcg_at_k": round(ndcg, 4),
            }
        )

    n = len(eval_queries) or 1
    return {
        "num_queries": len(eval_queries),
        "k": k,
        "recall_at_k": round(total_recall / n, 4),
        "mrr_at_k": round(total_mrr / n, 4),
        "ndcg_at_k": round(total_ndcg / n, 4),
        "per_query": per_query,
    }


if __name__ == "__main__":
    queries = json.loads((DATA_DIR / "eval_queries.json").read_text(encoding="utf-8"))
    assert abs(compute_recall_at_k(["d2", "d1"], {"d1", "d3"}, k=2) - 0.5) < 1e-6
    assert abs(compute_mrr_at_k(["d2", "d1"], {"d1", "d3"}, k=2) - 0.5) < 1e-6
    assert compute_ndcg_at_k(["d1", "d1"], {"d1", "d2"}, k=2) <= 1.0
    print(f"Loaded {len(queries)} eval queries and verified Recall/MRR/nDCG metrics.")
