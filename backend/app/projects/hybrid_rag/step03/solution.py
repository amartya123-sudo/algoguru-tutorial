import math
import re
from typing import Any


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric + underscore tokenization."""
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25Index:
    """Scratch Okapi BM25 lexical index with TF saturation (k1) and length norm (b)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[dict[str, Any]] = []
        self.doc_tokens: list[list[str]] = []
        self.doc_tfs: list[dict[str, int]] = []
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0

    def fit(self, chunks: list[dict[str, Any]]) -> "BM25Index":
        """Build inverted term statistics and smoothed IDF weights over chunks."""
        self.chunks = list(chunks)
        self.doc_tokens = []
        self.doc_tfs = []
        df: dict[str, int] = {}

        for chunk in self.chunks:
            combined = f"{chunk.get('section', '')} {chunk.get('text', '')}"
            tokens = tokenize(combined)
            self.doc_tokens.append(tokens)
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self.doc_tfs.append(tf)
            for term in tf:
                df[term] = df.get(term, 0) + 1

        n_docs = len(self.chunks)
        total_len = sum(len(t) for t in self.doc_tokens)
        self.avgdl = (total_len / n_docs) if n_docs > 0 else 0.0
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        return self

    def score_chunk(self, query_tokens: list[str], chunk_idx: int) -> float:
        """Compute BM25 score for a single chunk index."""
        if not self.chunks or self.avgdl <= 0.0:
            return 0.0
        dl = len(self.doc_tokens[chunk_idx])
        if dl == 0:
            return 0.0
        tf_map = self.doc_tfs[chunk_idx]
        norm_denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
        score = 0.0
        for term in query_tokens:
            freq = tf_map.get(term, 0)
            if freq <= 0:
                continue
            idf_val = self.idf.get(term, 0.0)
            score += idf_val * (freq * (self.k1 + 1.0)) / (freq + norm_denom_base)
        return score

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_chunk_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to top_k positive-scoring chunks sorted by (-score, chunk_id)."""
        if top_k <= 0 or not self.chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scored: list[dict[str, Any]] = []
        for idx, chunk in enumerate(self.chunks):
            if candidate_chunk_ids is not None and chunk["chunk_id"] not in candidate_chunk_ids:
                continue
            score = self.score_chunk(query_tokens, idx)
            if score > 0.0:
                scored.append({**chunk, "score": round(float(score), 6)})

        scored.sort(key=lambda item: (-item["score"], item["chunk_id"]))
        results = scored[:top_k]
        for rank, item in enumerate(results, start=1):
            item["rank"] = rank
        return results


if __name__ == "__main__":
    sample_chunks = [
        {"doc_id": "auth", "chunk_id": "auth_c0", "section": "Skew", "text": "ERR_TOKEN_SKEW_401 occurs after 30s leeway."},
        {"doc_id": "vec", "chunk_id": "vec_c0", "section": "HNSW", "text": "HNSW uses M=32 and ef_search=128 for fast search."},
    ]
    idx = BM25Index().fit(sample_chunks)
    hits = idx.search("ERR_TOKEN_SKEW_401", top_k=2)
    assert len(hits) == 1 and hits[0]["chunk_id"] == "auth_c0"
    print("BM25 hits:", hits)
