from typing import Any


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    k: int = 60,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Merge multiple ranked candidate lists via Reciprocal Rank Fusion: 1 / (k + rank)."""
    if k < 0:
        raise ValueError("RRF constant k must be non-negative")
    if top_k is not None and top_k <= 0:
        return []

    scores: dict[str, float] = {}
    sources_count: dict[str, int] = {}
    chunks_by_id: dict[str, dict[str, Any]] = {}

    for ranked_list in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, item in enumerate(ranked_list, start=1):
            cid = str(item["chunk_id"])
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank))
            sources_count[cid] = sources_count.get(cid, 0) + 1
            if cid not in chunks_by_id:
                chunks_by_id[cid] = dict(item)

    fused: list[dict[str, Any]] = []
    for cid, total_score in scores.items():
        merged = dict(chunks_by_id[cid])
        merged["rrf_score"] = round(float(total_score), 8)
        merged["sources_count"] = sources_count[cid]
        fused.append(merged)

    fused.sort(key=lambda item: (-item["rrf_score"], -item["sources_count"], item["chunk_id"]))
    if top_k is not None:
        fused = fused[:top_k]

    for new_rank, item in enumerate(fused, start=1):
        item["rank"] = new_rank
    return fused


if __name__ == "__main__":
    bm25_hits = [
        {"doc_id": "d1", "chunk_id": "c1", "text": "alpha"},
        {"doc_id": "d2", "chunk_id": "c2", "text": "beta"},
    ]
    dense_hits = [
        {"doc_id": "d3", "chunk_id": "c3", "text": "gamma"},
        {"doc_id": "d2", "chunk_id": "c2", "text": "beta"},
    ]
    fused = reciprocal_rank_fusion([bm25_hits, dense_hits], k=60, top_k=3)
    assert fused[0]["chunk_id"] == "c2"
    assert abs(fused[0]["rrf_score"] - (2.0 / 62.0)) < 1e-7
    print("Fused:", fused)
