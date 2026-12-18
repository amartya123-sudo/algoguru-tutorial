import json
import math
import re
from pathlib import Path
from typing import Any, Callable
import numpy as np
import pypdf
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/hybrid_rag"),
        Path("tutorials/hybrid_rag/data"),
        Path("data"),
        Path("/app/app/project_data/hybrid_rag"),
    ):
        if (candidate / "docs").exists():
            return candidate
    if "__file__" in globals():
        return Path(__file__).resolve().parent.parent / "data"
    return Path("/app/app/project_data/hybrid_rag")


DATA_DIR = resolve_data_dir()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def ingest_corpus(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    base_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    records: list[dict[str, Any]] = []
    docs_dir = base_dir / "docs"
    if docs_dir.exists():
        for md_path in sorted(docs_dir.glob("*.md")):
            raw = md_path.read_text(encoding="utf-8")
            category, body = "general", raw.strip()
            if raw.startswith("---"):
                parts = raw.split("---", 2)
                if len(parts) == 3:
                    for line in parts[1].splitlines():
                        if line.strip().lower().startswith("category:"):
                            category = line.split(":", 1)[1].strip().lower()
                    body = parts[2].strip()
            if body:
                records.append({"doc_id": md_path.stem, "source_type": "markdown", "category": category, "page": 1, "text": body})
    for pdf_path in sorted(base_dir.rglob("*.pdf")):
        reader = pypdf.PdfReader(str(pdf_path))
        for page_num, page_obj in enumerate(reader.pages, start=1):
            page_text = (page_obj.extract_text() or "").strip()
            if page_text:
                category = "architecture"
                for line in page_text.splitlines():
                    if line.strip().lower().startswith("category:"):
                        category = line.split(":", 1)[1].strip().lower()
                        break
                records.append({"doc_id": pdf_path.stem, "source_type": "pdf", "category": category, "page": page_num, "text": page_text})
    records.sort(key=lambda item: (item["doc_id"], item["page"]))
    return records


def chunk_documents(documents: list[dict[str, Any]], chunk_size: int = 60, overlap: int = 12) -> list[dict[str, Any]]:
    stride = chunk_size - overlap
    chunks: list[dict[str, Any]] = []
    for doc in documents:
        sections: list[tuple[str, str]] = []
        title, buf = "Overview", []
        for raw_line in str(doc.get("text", "")).splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if buf:
                    sections.append((title, " ".join(buf).strip()))
                    buf = []
                title = line.lstrip("#").strip() or "Overview"
            elif line.lower().startswith("category:"):
                continue
            else:
                buf.append(line)
        if buf:
            sections.append((title, " ".join(buf).strip()))
        local_idx = 0
        for sec, body in sections:
            words = body.split()
            start = 0
            while start < len(words):
                end = min(start + chunk_size, len(words))
                chunks.append({
                    "doc_id": doc["doc_id"],
                    "chunk_id": f"{doc['doc_id']}_p{doc['page']}_c{local_idx}",
                    "category": doc["category"],
                    "page": doc["page"],
                    "section": sec,
                    "word_count": end - start,
                    "text": " ".join(words[start:end]),
                })
                local_idx += 1
                if end == len(words):
                    break
                start += stride
    return chunks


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
            score = sum(self.idf.get(t, 0.0) * (tf_map[t] * (self.k1 + 1.0)) / (tf_map[t] + denom) for t in q_tokens if t in tf_map)
            if score > 0.0:
                scored.append({**chunk, "score": round(float(score), 6)})
        scored.sort(key=lambda item: (-item["score"], item["chunk_id"]))
        out = scored[:top_k]
        for r, item in enumerate(out, 1):
            item["rank"] = r
        return out


class DenseVectorIndex:
    def __init__(self, n_components: int = 12, random_state: int = 42) -> None:
        self.n_components, self.random_state = n_components, random_state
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


def filter_chunks_by_metadata(chunks: list[dict[str, Any]], category: str | None = None) -> list[dict[str, Any]]:
    if not category or not category.strip():
        return list(chunks)
    target = category.strip().lower()
    return [c for c in chunks if str(c.get("category", "")).strip().lower() == target]


def reciprocal_rank_fusion(ranked_lists: list[list[dict[str, Any]]], k: int = 60, top_k: int | None = None) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    sources: dict[str, int] = {}
    items: dict[str, dict[str, Any]] = {}
    for ranked in ranked_lists:
        seen: set[str] = set()
        for rank, item in enumerate(ranked, start=1):
            cid = str(item["chunk_id"])
            if cid in seen:
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            sources[cid] = sources.get(cid, 0) + 1
            items.setdefault(cid, dict(item))
    fused = [{**items[cid], "rrf_score": round(sc, 8), "sources_count": sources[cid]} for cid, sc in scores.items()]
    fused.sort(key=lambda item: (-item["rrf_score"], -item["sources_count"], item["chunk_id"]))
    if top_k is not None:
        fused = fused[:top_k]
    for r, item in enumerate(fused, 1):
        item["rank"] = r
    return fused


def rerank_passages(query: str, candidates: list[dict[str, Any]], top_k: int | None = None) -> list[dict[str, Any]]:
    if not candidates:
        return []
    q_tokens = tokenize(query)
    q_set = set(q_tokens)
    q_bigrams = list(zip(q_tokens, q_tokens[1:]))
    norm_q = re.sub(r"\s+", " ", query.lower()).strip()
    raw_rrf = [float(c.get("rrf_score", 1.0 / (60 + idx))) for idx, c in enumerate(candidates, 1)]
    max_rrf = max(raw_rrf) if max(raw_rrf) > 0 else 1.0
    out: list[dict[str, Any]] = []
    for cand, rrf_val in zip(candidates, raw_rrf):
        t_str, s_str = str(cand.get("text", "")), str(cand.get("section", ""))
        t_tokens = tokenize(t_str)
        cov = len(q_set & set(t_tokens)) / len(q_set) if q_set else 0.0
        sec = len(q_set & set(tokenize(s_str))) / len(q_set) if q_set else 0.0
        norm_t = re.sub(r"\s+", " ", t_str.lower()).strip()
        if norm_q and norm_q in norm_t:
            phrase = 1.0
        elif q_bigrams:
            t_bg = set(zip(t_tokens, t_tokens[1:]))
            phrase = 0.6 * (sum(1 for b in q_bigrams if b in t_bg) / len(q_bigrams))
        else:
            phrase = 0.0
        score = 0.45 * (rrf_val / max_rrf) + 0.30 * cov + 0.15 * phrase + 0.10 * sec
        out.append({**cand, "rerank_score": round(float(score), 6)})
    out.sort(key=lambda item: (-item["rerank_score"], item["chunk_id"]))
    if top_k is not None:
        out = out[:top_k]
    for r, item in enumerate(out, 1):
        item["rank"] = r
    return out


def assemble_cited_context(ranked_chunks: list[dict[str, Any]], max_words: int = 180) -> dict[str, Any]:
    unique: list[dict[str, Any]] = []
    seen_ids, seen_texts = set(), set()
    for ch in ranked_chunks:
        cid = str(ch["chunk_id"])
        txt = " ".join(str(ch.get("text", "")).split())
        if txt and cid not in seen_ids and txt not in seen_texts:
            seen_ids.add(cid)
            seen_texts.add(txt)
            unique.append({**ch, "text": txt})
    blocks, citations, used = [], [], 0
    for ch in unique:
        prefix = f"[{ch['doc_id']}#{ch['chunk_id']}] ({ch.get('section', 'General')})"
        p_words, t_words = prefix.split(), ch["text"].split()
        if used + len(p_words) + len(t_words) <= max_words:
            blocks.append(f"{prefix} {ch['text']}")
            citations.append({"doc_id": ch["doc_id"], "chunk_id": ch["chunk_id"], "section": ch.get("section", "General"), "page": int(ch.get("page", 1))})
            used += len(p_words) + len(t_words)
        elif not blocks and max_words > len(p_words):
            keep = max_words - len(p_words)
            blocks.append(f"{prefix} {' '.join(t_words[:keep])}")
            citations.append({"doc_id": ch["doc_id"], "chunk_id": ch["chunk_id"], "section": ch.get("section", "General"), "page": int(ch.get("page", 1))})
            used += len(p_words) + keep
            break
        else:
            break
    return {"context": "\n\n".join(blocks), "citations": citations, "used_words": used, "max_words": max_words, "dropped_count": len(unique) - len(citations)}


def evaluate_retrieval(eval_queries: list[dict[str, Any]], retrieve_fn: Callable[[str, str | None, int], list[dict[str, Any]]], k: int = 5) -> dict[str, Any]:
    total_rec = total_mrr = total_ndcg = 0.0
    for q_item in eval_queries:
        rel = set(q_item.get("relevant_doc_ids", []))
        docs = [str(h["doc_id"]) for h in retrieve_fn(q_item["query"], q_item.get("category_filter"), k)]
        total_rec += (len(set(docs[:k]) & rel) / len(rel)) if rel else 1.0
        mrr = 0.0
        for rank, d in enumerate(docs[:k], 1):
            if d in rel:
                mrr = 1.0 / rank
                break
        total_mrr += mrr
        dcg, seen = 0.0, set()
        for rank, d in enumerate(docs[:k], 1):
            if d in rel and d not in seen:
                seen.add(d)
                dcg += 1.0 / math.log2(rank + 1)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel), k) + 1)) if rel else 1.0
        total_ndcg += (dcg / idcg) if idcg > 0 else 0.0
    n = len(eval_queries) or 1
    return {
        "num_queries": len(eval_queries),
        "k": k,
        "recall_at_k": round(total_rec / n, 4),
        "mrr_at_k": round(total_mrr / n, 4),
        "ndcg_at_k": round(total_ndcg / n, 4),
    }


class HybridRAGEngine:
    """End-to-end Hybrid Retrieval, RRF, Reranking, Citation & Benchmark Engine."""

    def __init__(
        self,
        chunk_size: int = 60,
        overlap: int = 12,
        rrf_k: int = 60,
        n_components: int = 12,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.rrf_k = rrf_k
        self.n_components = n_components
        self.documents: list[dict[str, Any]] = []
        self.chunks: list[dict[str, Any]] = []
        self.bm25_index = BM25Index()
        self.dense_index = DenseVectorIndex(n_components=n_components)

    def index_corpus(self, data_dir: str | Path | None = None) -> dict[str, int]:
        """Ingest corpus, chunk documents, fit BM25 and Dense indexes, and return counts."""
        self.documents = ingest_corpus(data_dir)
        self.chunks = chunk_documents(
            self.documents,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )
        self.bm25_index.fit(self.chunks)
        self.dense_index.fit(self.chunks)
        return {"documents": len(self.documents), "chunks": len(self.chunks)}

    def retrieve(
        self,
        query: str,
        category_filter: str | None = None,
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """Retrieve ranked chunks using mode in {'bm25', 'dense', 'hybrid_rrf', 'hybrid'}."""
        if top_k <= 0 or not self.chunks:
            return []
        eligible = filter_chunks_by_metadata(self.chunks, category=category_filter)
        if not eligible:
            return []
        allowed_ids = {c["chunk_id"] for c in eligible}

        if mode == "bm25":
            return self.bm25_index.search(query, top_k=top_k, candidate_chunk_ids=allowed_ids)
        if mode == "dense":
            return self.dense_index.search(query, top_k=top_k, candidate_chunk_ids=allowed_ids)

        candidate_k = max(top_k * 2, 10)
        bm25_hits = self.bm25_index.search(query, top_k=candidate_k, candidate_chunk_ids=allowed_ids)
        dense_hits = self.dense_index.search(query, top_k=candidate_k, candidate_chunk_ids=allowed_ids)

        if mode == "hybrid_rrf":
            return reciprocal_rank_fusion([bm25_hits, dense_hits], k=self.rrf_k, top_k=top_k)
        if mode == "hybrid":
            fused = reciprocal_rank_fusion([bm25_hits, dense_hits], k=self.rrf_k, top_k=max(top_k * 2, 12))
            return rerank_passages(query, fused, top_k=top_k)

        raise ValueError(f"Unsupported retrieval mode: {mode}")

    def answer_query(
        self,
        query: str,
        category_filter: str | None = None,
        top_k: int = 5,
        max_words: int = 180,
    ) -> dict[str, Any]:
        """Run full retrieve -> fuse -> rerank -> cite pipeline for a user query."""
        results = self.retrieve(query, category_filter=category_filter, top_k=top_k, mode="hybrid")
        assembled = assemble_cited_context(results, max_words=max_words)
        return {
            "query": query,
            "category_filter": category_filter,
            "results": results,
            "context": assembled["context"],
            "citations": assembled["citations"],
            "used_words": assembled["used_words"],
        }

    def benchmark(self, eval_queries: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
        """Compare 'bm25', 'dense', and 'hybrid' pipelines on eval_queries."""
        bm25_report = evaluate_retrieval(
            eval_queries,
            lambda q, cat, top_k: self.retrieve(q, category_filter=cat, top_k=top_k, mode="bm25"),
            k=k,
        )
        dense_report = evaluate_retrieval(
            eval_queries,
            lambda q, cat, top_k: self.retrieve(q, category_filter=cat, top_k=top_k, mode="dense"),
            k=k,
        )
        hybrid_report = evaluate_retrieval(
            eval_queries,
            lambda q, cat, top_k: self.retrieve(q, category_filter=cat, top_k=top_k, mode="hybrid"),
            k=k,
        )
        return {
            "bm25": bm25_report,
            "dense": dense_report,
            "hybrid": hybrid_report,
            "hybrid_beats_bm25_ndcg": hybrid_report["ndcg_at_k"] > bm25_report["ndcg_at_k"],
            "hybrid_beats_dense_ndcg": hybrid_report["ndcg_at_k"] > dense_report["ndcg_at_k"],
        }


if __name__ == "__main__":
    engine = HybridRAGEngine()
    stats = engine.index_corpus(DATA_DIR)
    queries = json.loads((DATA_DIR / "eval_queries.json").read_text(encoding="utf-8"))
    report = engine.benchmark(queries, k=5)
    assert report["hybrid_beats_bm25_ndcg"] and report["hybrid_beats_dense_ndcg"]
    print("Indexed:", stats)
    print("Benchmark:", report)
