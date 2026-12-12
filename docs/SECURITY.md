# Security Policy

- **No Arbitrary Code Execution:** Pattern Packs serialize strictly as JSON (`PatternPack`); `pickle`/`eval`/`exec` are prohibited.
- **Cryptographic Verification:** Packs support SHA-256 content digests plus HMAC-SHA256 or Ed25519 asymmetric signatures.
- **API Access Control:** SHA-256 hashed `X-API-Key` authentication, RBAC (`admin`, `contributor`, `reader`), per-key `tenant_id` isolation, sliding-window rate limiting, and append-only audit logs.
- **Static Analysis:** Verified with `bandit -r src -q` (0 issues).
