---
category: billing
---
# Billing Tiers, Quotas & Enterprise SLA

## Workspace Tier Quotas & Rate Limits
NexusCloud offers three predictable retrieval workspace tiers. The `Starter` tier (`TIER-STARTER-0`) is free up to `10,000` indexed chunks and `5` queries per second (QPS), enforcing hard `HTTP 429` throttling past burst limits. The `Pro` tier (`TIER-PRO-99`) costs `$99` per month, supports `250,000` indexed chunks, unlocks `50` QPS sustained throughput, and enables hybrid BM25 plus dense reranking by default. The `Enterprise` tier (`TIER-ENT-CUSTOM`) provides custom chunk capacity, `500` QPS baseline, and dedicated HNSW shards.

## Usage Metering & Overage Charges
Every hybrid search call records the count of candidate passages scanned and reranked in immutable metering logs. On `Pro` workspaces (`TIER-PRO-99`), traffic may burst up to `2x` the baseline QPS without hard drops; overage reranking incurs `$0.04` per `1,000` candidate passages above the monthly `2,000,000` passage allowance. Metadata pre-filtering reduces billed passage scans because out-of-scope tenant documents are pruned before dense scoring and reranking execute.

## Enterprise SLA & Dedicated Index Isolation
`Enterprise` (`TIER-ENT-CUSTOM`) contracts include a financially backed `99.95%` monthly uptime SLA with service credits for downtime exceeding `21.6` minutes per month. Enterprise tenants receive strict physical or logical shard isolation enforced via mandatory `tenant_id` metadata pre-filters prior to graph traversal, along with `30` day immutable query audit logs for compliance reviews.
