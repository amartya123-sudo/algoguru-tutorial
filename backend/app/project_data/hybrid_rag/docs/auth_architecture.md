---
category: security
---
# Authentication & Token Architecture

## Token Issuance & RS256 Signing
All external API requests authenticate using short-lived OAuth2 JSON Web Tokens (JWT) signed with asymmetric `RS256` 2048-bit RSA keys. Every issued token carries key identifier header `kid: k-2026-q4`, issuer `https://auth.nexuscloud.internal`, audience `api.nexuscloud.internal`, and a strict `900` second (`15` minute) lifetime. Refresh tokens use opaque 256-bit cryptographic nonces stored as SHA-256 hashes and enforce single-use rotation: presenting an already-rotated refresh token immediately invalidates the entire token family to stop replay attacks.

## JWKS Rotation & Clock Skew Handling
Edge gateways verify access signatures locally using public keys published at `/.well-known/jwks.json`. Gateways respect `Cache-Control: max-age=300` with a `60` second `stale-while-revalidate` window so key lookups never block live request paths. During scheduled quarterly rotations, both incoming and outgoing keys remain active in the JWKS bundle for a `24` hour dual-key overlap window. Signature validation allows `leeway_seconds=30` on `nbf` and `exp` timestamps; requests exceeding `30` seconds of clock drift fail deterministically with error code `ERR_TOKEN_SKEW_401`.

## Zero-Trust Gateway & Session Revocation
Because JWT access tokens are stateless, immediate logout or compromised credential containment relies on a compact Redis revocation bloom filter named `revoked_jti_set`. Control-plane revocation events broadcast over regional pub-sub channels and propagate to all Envoy edge proxies within `150` milliseconds. Gateways reject revoked `jti` claims with `HTTP 401` before upstream routing, ensuring stolen bearer credentials cannot access protected search or billing endpoints.
