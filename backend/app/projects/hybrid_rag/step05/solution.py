import math
import re
from typing import Any
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.chunks: list[dict[str, Any]] = []
        self.doc_tokens: list[list[str]] = []
        self.doc_tfs: list[dict[str, int]] = []
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0

    def fit(self, chunks: list[dict[str, Any]]) -> "BM25Index":
        self.chunks = list(chunks)
        self.doc_tokens, self.doc_tfs = [], []
        df: dict[str, int] = {}
        for chunk in self.chunks:
            tokens = tokenize(f"{chunk.get('section', '')} {chunk.get('text', '')}")
            self.doc_tokens.append(tokens)
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self.doc_tfs.append(tf)
            for term in tf:
                df[term] = df.get(term, 0) + 1
        n_docs = len(self.chunks)
        self.avgdl = (sum(len(t) for t in self.doc_tokens) / n_docs) if n_docs else 0.0
        self.idf = {t: math.log((n_docs - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}
        return self

    def search(self, query: str, top_k: int = 5, candidate_chunk_ids: set[str] | None = None) -> list[dict[str, Any]]:
        if top_k <= 0 or not self.chunks or self.avgdl <= 0.0:
            return []
        q_tokens = tokenize(query)
        scored: list[dict[str, Any]] = []
        for idx, chunk in enumerate(self.chunks):
            if candidate_chunk_ids is not None and chunk["chunk_id"] not in candidate_chunk_ids:
                continue
            dl = len(self.doc_tokens[idx])
            if dl == 0:
                continue
            tf_map = self.doc_tfs[idx]
            denom = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            score = sum(
                self.idf.get(t, 0.0) * (tf_map[t] * (self.k1 + 1.0)) / (tf_map[t] + denom)
                for t in q_tokens
                if t in tf_map
            )
            if score > 0.0:
                scored.append({**chunk, "score": round(float(score), 6)})
        scored.sort(key=lambda item: (-item["score"], item["chunk_id"]))
        out = scored[:top_k]
        for r, item in enumerate(out, 1):
            item["rank"] = r
        return out


class DenseVectorIndex:
    def __init__(self, n_components: int = 12, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.svd: TruncatedSVD | None = None
        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def fit(self, chunks: list[dict[str, Any]]) -> "DenseVectorIndex":
        self.chunks = list(chunks)
        if not self.chunks:
            return self
        tfidf = self.vectorizer.fit_transform([f"{c.get('section', '')} {c.get('text', '')}" for c in self.chunks])
        min_dim = min(tfidf.shape)
        if min_dim > 1:
            self.svd = TruncatedSVD(n_components=max(1, min(self.n_components, min_dim - 1)), random_state=self.random_state)
            proj = self.svd.fit_transform(tfidf)
        else:
            self.svd = None
            proj = tfidf.toarray()
        self.embeddings = normalize(np.asarray(proj, dtype=np.float64), norm="l2", axis=1)
        return self

    def search(self, query: str, top_k: int = 5, candidate_chunk_ids: set[str] | None = None) -> list[dict[str, Any]]:
        if top_k <= 0 or not self.chunks:
            return []
        q_tfidf = self.vectorizer.transform([query])
        q_vec = np.asarray(self.svd.transform(q_tfidf)[0] if self.svd else q_tfidf.toarray()[0], dtype=np.float64)
        norm = float(np.linalg.norm(q_vec))
        q_vec = (q_vec / norm) if norm > 1e-12 else np.zeros_like(q_vec)
        scores = self.embeddings @ q_vec
        scored = [
            {**chunk, "score": round(float(scores[idx]), 6)}
            for idx, chunk in enumerate(self.chunks)
            if candidate_chunk_ids is None or chunk["chunk_id"] in candidate_chunk_ids
        ]
        scored.sort(key=lambda item: (-item["score"], item["chunk_id"]))
        out = scored[:top_k]
        for r, item in enumerate(out, 1):
            item["rank"] = r
        return out


def filter_chunks_by_metadata(
    chunks: list[dict[str, Any]],
    category: str | None = None,
    doc_ids: set[str] | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Pre-filter chunks by case-insensitive category and/or allowed doc_ids."""
    target_cat = category.strip().lower() if isinstance(category, str) and category.strip() else None
    allowed_docs = set(doc_ids) if doc_ids is not None else None

    filtered: list[dict[str, Any]] = []
    for chunk in chunks:
        if target_cat is not None and str(chunk.get("category", "")).strip().lower() != target_cat:
            continue
        if allowed_docs is not None and chunk.get("doc_id") not in allowed_docs:
            continue
        filtered.append(chunk)
    return filtered


def filter_and_collect_candidates(
    query: str,
    chunks: list[dict[str, Any]],
    bm25_index: BM25Index,
    dense_index: DenseVectorIndex,
    category: str | None = None,
    doc_ids: set[str] | list[str] | None = None,
    candidate_k: int = 10,
) -> dict[str, Any]:
    """Pre-filter eligible chunk IDs BEFORE retrieving BM25 and Dense candidates."""
    filtered = filter_chunks_by_metadata(chunks, category=category, doc_ids=doc_ids)
    allowed_ids = {chunk["chunk_id"] for chunk in filtered}

    if not allowed_ids or candidate_k <= 0:
        return {
            "filtered_count": len(filtered),
            "bm25_results": [],
            "dense_results": [],
        }

    bm25_hits = bm25_index.search(query, top_k=candidate_k, candidate_chunk_ids=allowed_ids)
    dense_hits = dense_index.search(query, top_k=candidate_k, candidate_chunk_ids=allowed_ids)
    return {
        "filtered_count": len(filtered),
        "bm25_results": bm25_hits,
        "dense_results": dense_hits,
    }


if __name__ == "__main__":
    chunks = [
        {"doc_id": "bill", "chunk_id": "b1", "category": "billing", "section": "Latency", "text": "latency spike fallback billing notice latency latency"},
        {"doc_id": "bill", "chunk_id": "b2", "category": "billing", "section": "Quotas", "text": "overage metering and starter rate limits"},
        {"doc_id": "inc", "chunk_id": "i1", "category": "incident", "section": "Outage", "text": "circuit breaker fallback when dense latency exceeds 120ms"},
        {"doc_id": "inc", "chunk_id": "i2", "category": "incident", "section": "Summary", "text": "November outage burned monthly error budget"},
    ]
    bm25 = BM25Index().fit(chunks)
    dense = DenseVectorIndex(n_components=3).fit(chunks)
    collected = filter_and_collect_candidates("latency fallback", chunks, bm25, dense, category="incident", candidate_k=2)
    assert collected["filtered_count"] == 2
    assert collected["bm25_results"][0]["chunk_id"] == "i1"
    print("Collected:", collected)
