---
category: operations
---
# Retrieval Deployment & Rollback Runbook

## Blue-Green Index Rollouts
New chunking schemas, SVD projection matrices, and HNSW vector shards never mutate live serving nodes in place. Instead, release automation compiles an immutable candidate index on shadow builder instances and warms memory-mapped graph pages using `vmtouch` preload passes. Traffic shifts only after shadow health probes confirm zero cold-start page faults during synthetic warmup bursts.

## Canary Recall & Latency Gates
Before expanding traffic from the `5%` canary cohort to `100%` production, CI/CD executes the deterministic offline retrieval suite (`eval_queries.json`). Promotion requires `nDCG@5 >= 0.80`, `Recall@5 >= 0.85`, and end-to-end retrieval `p99 <= 45ms`. Any regression on lexical identifiers or metadata-filtered queries automatically halts the rollout and alerts the search platform owner.

## Snapshot Rollback Procedure
If live monitoring detects a recall drop or elevated tail latency after promotion, operators execute `ragctl index promote --snapshot prev-stable`. Because BM25 inverted postings and dense L2-normalized embedding matrices are versioned together as atomic snapshots, rollback completes within `90` seconds with zero re-indexing downtime.
