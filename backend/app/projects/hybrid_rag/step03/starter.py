import math
import re
from typing import Any


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric + underscore tokenization."""
    # TODO: Return re.findall(r"[a-z0-9_]+", text.lower())
    raise NotImplementedError("Implement tokenize")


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
        """Build inverted term statistics and smoothed IDF weights over chunks.

        Use smoothed IDF:
          idf(t) = math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
        Index combined f"{chunk.get('section', '')} {chunk.get('text', '')}".
        """
        # TODO: Populate doc_tokens, doc_tfs, avgdl, and idf.
        raise NotImplementedError("Implement BM25Index.fit")

    def score_chunk(self, query_tokens: list[str], chunk_idx: int) -> float:
        """Compute BM25 score for a single chunk index."""
        # TODO: Sum idf[t] * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
        raise NotImplementedError("Implement BM25Index.score_chunk")

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_chunk_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to top_k positive-scoring chunks sorted by (-score, chunk_id)."""
        # TODO: Score eligible chunks (filtering by candidate_chunk_ids if given),
        # keep positive scores > 0.0, sort, and return top_k dicts with 'score' and 'rank'.
        raise NotImplementedError("Implement BM25Index.search")


if __name__ == "__main__":
    sample_chunks = [
        {"doc_id": "auth", "chunk_id": "auth_c0", "section": "Skew", "text": "ERR_TOKEN_SKEW_401 occurs after 30s leeway."},
        {"doc_id": "vec", "chunk_id": "vec_c0", "section": "HNSW", "text": "HNSW uses M=32 and ef_search=128 for fast search."},
    ]
    idx = BM25Index().fit(sample_chunks)
    print(idx.search("ERR_TOKEN_SKEW_401", top_k=2))
