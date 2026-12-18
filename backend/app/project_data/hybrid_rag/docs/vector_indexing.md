---
category: search
---
# Vector Indexing & Hybrid Retrieval Design

## HNSW Graph Parameters & Memory Layout
Our dense retrieval layer stores 384-dimensional normalized passage embeddings inside a Hierarchical Navigable Small World (HNSW) approximate nearest neighbor graph. Production shards build with `M=32` bidirectional edges per node and `ef_construction=200` to maintain clean multi-layer connectivity. At query time, `ef_search=128` achieves `98.4%` recall@10 relative to exact brute-force scan while holding p99 traversal latency below `18ms` per shard.

## Quantization & Cosine Normalization
To control memory cost at scale, shard workers apply scalar `int8` quantization over `float32` vectors, reducing RAM usage by `3.7x` with under `0.4%` nDCG degradation. Every passage vector and query vector is strictly L2-normalized (`||v||_2 = 1.0`) prior to indexing so cosine similarity reduces to a SIMD dot product. Unnormalized dot products would disproportionately favor verbose boilerplate passages with large vector magnitudes over concise authoritative answers.

## Lexical BM25 & Hybrid Fusion Tuning
Dense embeddings excel at paraphrased queries and conceptual matches, yet regularly miss rare identifiers such as error codes (`ERR_TOKEN_SKEW_401`), configuration flags (`ef_search=128`), or billing SKU strings (`TIER-PRO-99`). Conversely, BM25 lexical scoring with term-frequency saturation `k1=1.5` and document-length normalization `b=0.75` matches exact rare terms accurately via smoothed IDF weights. Combining BM25 and dense cosine rankings via Reciprocal Rank Fusion (`rrf_k=60`) merges both signals robustly without brittle score normalization across incompatible scales.
