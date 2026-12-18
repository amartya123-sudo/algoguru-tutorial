from typing import Any
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class DenseVectorIndex:
    """Offline dense cosine retriever using subword TF-IDF + TruncatedSVD projection."""

    def __init__(self, n_components: int = 12, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )
        self.svd: TruncatedSVD | None = None
        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def fit(self, chunks: list[dict[str, Any]]) -> "DenseVectorIndex":
        """Fit TfidfVectorizer + TruncatedSVD on chunks and store L2-normalized embeddings."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.svd = None
            self.embeddings = np.empty((0, 0), dtype=np.float64)
            return self

        corpus = [f"{c.get('section', '')} {c.get('text', '')}" for c in self.chunks]
        tfidf = self.vectorizer.fit_transform(corpus)
        min_dim = min(tfidf.shape)
        if min_dim > 1:
            effective_components = max(1, min(self.n_components, min_dim - 1))
            self.svd = TruncatedSVD(
                n_components=effective_components,
                random_state=self.random_state,
            )
            projected = self.svd.fit_transform(tfidf)
        else:
            self.svd = None
            projected = tfidf.toarray()

        self.embeddings = normalize(np.asarray(projected, dtype=np.float64), norm="l2", axis=1)
        return self

    def encode_query(self, query: str) -> np.ndarray:
        """Project and L2-normalize a query into a 1D dense vector (zero vector if norm == 0)."""
        if not self.chunks:
            return np.empty((0,), dtype=np.float64)
        q_tfidf = self.vectorizer.transform([query])
        if self.svd is not None:
            q_proj = self.svd.transform(q_tfidf)[0]
        else:
            q_proj = q_tfidf.toarray()[0]
        q_vec = np.asarray(q_proj, dtype=np.float64)
        norm = float(np.linalg.norm(q_vec))
        if norm <= 1e-12:
            return np.zeros_like(q_vec)
        return q_vec / norm

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_chunk_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Rank eligible chunks by cosine similarity (dot product of L2-normalized vectors)."""
        if top_k <= 0 or not self.chunks:
            return []
        q_vec = self.encode_query(query)
        scores = self.embeddings @ q_vec

        scored: list[dict[str, Any]] = []
        for idx, chunk in enumerate(self.chunks):
            if candidate_chunk_ids is not None and chunk["chunk_id"] not in candidate_chunk_ids:
                continue
            scored.append({**chunk, "score": round(float(scores[idx]), 6)})

        scored.sort(key=lambda item: (-item["score"], item["chunk_id"]))
        results = scored[:top_k]
        for rank, item in enumerate(results, start=1):
            item["rank"] = rank
        return results


if __name__ == "__main__":
    sample_chunks = [
        {"doc_id": "auth", "chunk_id": "auth_c0", "section": "Revocation", "text": "Redis revocation bloom filter stops compromised bearer tokens."},
        {"doc_id": "vec", "chunk_id": "vec_c0", "section": "Quantization", "text": "Scalar int8 quantization preserves L2-normalized cosine similarity."},
        {"doc_id": "bill", "chunk_id": "bill_c0", "section": "Quotas", "text": "Starter tier enforces HTTP 429 throttling above 5 QPS."},
        {"doc_id": "ops", "chunk_id": "ops_c0", "section": "Rollout", "text": "Blue-green shadow index builds preload memory-mapped HNSW pages."},
    ]
    dense = DenseVectorIndex(n_components=3).fit(sample_chunks)
    hits = dense.search("revoking stolen tokens", top_k=2)
    assert hits[0]["chunk_id"] == "auth_c0"
    assert np.allclose(np.linalg.norm(dense.embeddings, axis=1), 1.0, atol=1e-5)
    print("Dense hits:", hits)
