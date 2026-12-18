---
category: incident
---
# Postmortem INC-2026-114: Search & Auth Outage

## Incident Timeline (INC-2026-114)
On November 14, 2026 at 14:12 UTC, `us-east-1` experienced a `42` minute degraded window affecting `18.6%` of retrieval API calls and burning `14.8%` of the monthly error budget. Alerts triggered simultaneously on elevated `ERR_TOKEN_SKEW_401` rejections at the ingress proxy and `P99_VECTOR_TIMEOUT` spikes exceeding `250ms` in the dense ANN cluster. Mitigation completed at 14:54 UTC after rolling back the stale proxy configuration and pausing background shard compaction.

## Root Cause: Stale JWKS Cache & Compaction Contention
Two independent issues interacted during the incident window. First, a gateway daemon patch ignored `Cache-Control` headers and pinned expired signing key `k-2026-q3` past the `24` hour rotation boundary, causing valid tokens signed by `k-2026-q4` to fail signature verification. Second, an unthrottled HNSW segment compaction job saturated NVMe disk IOPS on primary query nodes, pushing dense vector traversal latency beyond the `250ms` gateway deadline (`P99_VECTOR_TIMEOUT`) while BM25 lexical nodes remained healthy at `9ms`.

## Remediation & Circuit Breaker Actions
Engineering deployed three permanent safeguards after INC-2026-114. First, Envoy proxies now enforce `stale-while-revalidate=60` and expose a Prometheus gauge `jwks_key_age_seconds` that pages on-call if keys lag more than `10` minutes. Second, HNSW compaction runs exclusively on isolated non-serving builder nodes before blue-green promotion. Third, a circuit breaker trips if dense retrieval latency exceeds `120ms`, temporarily degrading gracefully to BM25 lexical search instead of dropping tenant requests.
