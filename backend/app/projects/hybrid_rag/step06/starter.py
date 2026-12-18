from typing import Any


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    k: int = 60,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Merge multiple ranked candidate lists via Reciprocal Rank Fusion: 1 / (k + rank).

    Ranks are 1-indexed positions within each list. Return fused dicts containing
    original fields plus 'rrf_score', 'sources_count', and 1-indexed 'rank',
    sorted by (-rrf_score, -sources_count, chunk_id).
    """
    # TODO: Validate k >= 0, accumulate 1.0 / (k + rank) per unique chunk_id across lists,
    # sort deterministically, assign 'rank', and slice [:top_k] when top_k is given.
    raise NotImplementedError("Implement reciprocal_rank_fusion")


if __name__ == "__main__":
    bm25_hits = [
        {"doc_id": "d1", "chunk_id": "c1", "text": "alpha"},
        {"doc_id": "d2", "chunk_id": "c2", "text": "beta"},
    ]
    dense_hits = [
        {"doc_id": "d3", "chunk_id": "c3", "text": "gamma"},
        {"doc_id": "d2", "chunk_id": "c2", "text": "beta"},
    ]
    print(reciprocal_rank_fusion([bm25_hits, dense_hits], k=60, top_k=3))
