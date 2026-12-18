import numpy as np


def validate(namespace):
    DenseVectorIndex = namespace.get("DenseVectorIndex")
    assert DenseVectorIndex is not None, "Define class 'DenseVectorIndex'."
    try:
        chunks = [
            {"doc_id": "auth", "chunk_id": "c1", "section": "Revocation", "text": "Redis revocation bloom filter immediately blocks compromised bearer tokens."},
            {"doc_id": "vec", "chunk_id": "c2", "section": "Quantization", "text": "Scalar int8 quantization preserves L2-normalized cosine similarity."},
            {"doc_id": "bill", "chunk_id": "c3", "section": "Quotas", "text": "Starter tier enforces HTTP 429 throttling above five queries per second."},
            {"doc_id": "ops", "chunk_id": "c4", "section": "Rollout", "text": "Blue-green shadow index builds preload memory-mapped HNSW pages."},
        ]
        # Intentionally pass n_components > len(chunks) to verify dimension capping
        dense = DenseVectorIndex(n_components=32, random_state=42).fit(chunks)
        assert isinstance(dense.embeddings, np.ndarray), "embeddings must be a NumPy ndarray."
        assert dense.embeddings.shape[0] == len(chunks), "embeddings must have one row per chunk."

        norms = np.linalg.norm(dense.embeddings, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5), "All chunk embeddings must be L2-normalized to unit norm."

        empty_q = dense.encode_query("")
        assert np.all(np.isfinite(empty_q)), "encode_query('') must produce finite values without NaNs."

        hits = dense.search("revoking compromised tokens", top_k=3)
        assert len(hits) == 3, "search must return top_k=3 results."
        assert hits[0]["chunk_id"] == "c1", f"Expected c1 top match for morphological token revocation query, got {hits[0]}"
        scores = [h["score"] for h in hits]
        assert scores == sorted(scores, reverse=True), "Results must be sorted descending by cosine score."
        assert all(-1.0001 <= s <= 1.0001 for s in scores), "Cosine similarity scores must lie in [-1, 1]."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Dense retriever validation failed: {exc}") from exc
    return "Well done! Dense TF-IDF + SVD projection and L2 cosine scoring work cleanly."
