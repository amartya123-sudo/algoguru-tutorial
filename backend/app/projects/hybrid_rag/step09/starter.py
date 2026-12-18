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
    # TODO: Return 1.0 if relevant_doc_ids is empty; otherwise |unique_top_k & relevant| / |relevant|.
    raise NotImplementedError("Implement compute_recall_at_k")


def compute_mrr_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Reciprocal rank (1 / rank) of the first relevant doc within top k, else 0.0."""
    # TODO: Scan 1-indexed positions in retrieved_doc_ids[:k] and return 1.0 / rank on first hit.
    raise NotImplementedError("Implement compute_mrr_at_k")


def compute_ndcg_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Novelty-aware binary nDCG@k so duplicate chunks of a doc never inflate score > 1.0."""
    # TODO: For r, doc_id in enumerate(retrieved_doc_ids[:k], 1), count gain 1.0 / log2(r + 1)
    # on the FIRST occurrence of each doc_id in relevant_doc_ids; divide DCG by ideal IDCG.
    raise NotImplementedError("Implement compute_ndcg_at_k")


def evaluate_retrieval(
    eval_queries: list[dict[str, Any]],
    retrieve_fn: Callable[[str, str | None, int], list[dict[str, Any]]],
    k: int = 5,
) -> dict[str, Any]:
    """Run retrieve_fn(query, category_filter, k) over eval_queries and aggregate metrics.

    Return:
      {
        "num_queries": int,
        "k": int,
        "recall_at_k": float,
        "mrr_at_k": float,
        "ndcg_at_k": float,
        "per_query": [...],
      }
    """
    # TODO: Iterate through eval_queries, compute recall/mrr/ndcg per query, and average them.
    raise NotImplementedError("Implement evaluate_retrieval")


if __name__ == "__main__":
    queries = json.loads((DATA_DIR / "eval_queries.json").read_text(encoding="utf-8"))
    print(f"Loaded {len(queries)} evaluation queries.")
    print("Sample Recall@3:", compute_recall_at_k(["d2", "d1"], {"d1", "d3"}, k=2))
