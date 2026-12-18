import re
from typing import Any


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def rerank_passages(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int | None = None,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Rerank fused candidates using RRF score, keyword coverage, phrase match, and section alignment.

    Default weights: {"rrf": 0.45, "coverage": 0.30, "phrase": 0.15, "section": 0.10}
    Return dicts sorted by (-rerank_score, chunk_id) with 'rerank_score',
    'rerank_features', and updated 1-indexed 'rank'.
    """
    # TODO: Normalize RRF scores across candidates, compute query token coverage in text,
    # exact phrase / bigram match bonus, and section title token overlap; combine via weights.
    raise NotImplementedError("Implement rerank_passages")


if __name__ == "__main__":
    cands = [
        {"doc_id": "d1", "chunk_id": "c1", "section": "General", "text": "latency budgets apply across proxies", "rrf_score": 0.032},
        {"doc_id": "d2", "chunk_id": "c2", "section": "JWKS Rotation", "text": "ERR_TOKEN_SKEW_401 occurs after 30s leeway during JWKS rotation", "rrf_score": 0.028},
    ]
    print(rerank_passages("JWKS rotation leeway", cands, top_k=2))
