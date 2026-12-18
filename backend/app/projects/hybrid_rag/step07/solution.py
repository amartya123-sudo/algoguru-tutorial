import re
from typing import Any


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


_DEFAULT_WEIGHTS = {
    "rrf": 0.45,
    "coverage": 0.30,
    "phrase": 0.15,
    "section": 0.10,
}


def rerank_passages(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int | None = None,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Rerank fused candidates using RRF score, keyword coverage, phrase match, and section alignment."""
    if not candidates or (top_k is not None and top_k <= 0):
        return []

    w = {**_DEFAULT_WEIGHTS, **(weights or {})}
    q_tokens = tokenize(query)
    q_set = set(q_tokens)
    q_bigrams = list(zip(q_tokens, q_tokens[1:]))
    norm_query = re.sub(r"\s+", " ", query.lower()).strip()

    raw_rrf = [
        float(c["rrf_score"]) if "rrf_score" in c else (1.0 / (60.0 + idx))
        for idx, c in enumerate(candidates, start=1)
    ]
    max_rrf = max(raw_rrf) if raw_rrf and max(raw_rrf) > 0.0 else 1.0

    reranked: list[dict[str, Any]] = []
    for cand, rrf_val in zip(candidates, raw_rrf):
        text_str = str(cand.get("text", ""))
        section_str = str(cand.get("section", ""))
        norm_text = re.sub(r"\s+", " ", text_str.lower()).strip()
        text_tokens = tokenize(text_str)
        text_set = set(text_tokens)
        section_set = set(tokenize(section_str))

        rrf_feat = rrf_val / max_rrf
        coverage_feat = (len(q_set & text_set) / len(q_set)) if q_set else 0.0
        section_feat = (len(q_set & section_set) / len(q_set)) if q_set else 0.0

        if norm_query and norm_query in norm_text:
            phrase_feat = 1.0
        elif q_bigrams:
            text_bigrams = set(zip(text_tokens, text_tokens[1:]))
            matched_bigrams = sum(1 for bg in q_bigrams if bg in text_bigrams)
            phrase_feat = 0.6 * (matched_bigrams / len(q_bigrams))
        else:
            phrase_feat = 0.0

        score = (
            w["rrf"] * rrf_feat
            + w["coverage"] * coverage_feat
            + w["phrase"] * phrase_feat
            + w["section"] * section_feat
        )
        updated = dict(cand)
        updated["rerank_score"] = round(float(score), 6)
        updated["rerank_features"] = {
            "rrf": round(rrf_feat, 4),
            "coverage": round(coverage_feat, 4),
            "phrase": round(phrase_feat, 4),
            "section": round(section_feat, 4),
        }
        reranked.append(updated)

    reranked.sort(key=lambda item: (-item["rerank_score"], item["chunk_id"]))
    if top_k is not None:
        reranked = reranked[:top_k]

    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank
    return reranked


if __name__ == "__main__":
    cands = [
        {"doc_id": "d1", "chunk_id": "c1", "section": "General", "text": "latency budgets apply across proxies", "rrf_score": 0.032},
        {"doc_id": "d2", "chunk_id": "c2", "section": "JWKS Rotation", "text": "ERR_TOKEN_SKEW_401 occurs after 30s leeway during JWKS rotation", "rrf_score": 0.028},
    ]
    out = rerank_passages("JWKS rotation leeway", cands, top_k=2)
    assert out[0]["chunk_id"] == "c2"
    print("Reranked:", out)
