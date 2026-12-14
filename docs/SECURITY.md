# Security Policy (`VeriPattern` / formerly `UPI`)

- **No Arbitrary Code Execution:** Pattern Packs (`.vpack.json` and legacy `.upipack.json`) serialize strictly as JSON (`PatternPack`); `pickle`/`eval`/`exec`/`subprocess` keys or payloads are rejected automatically.
- **Cryptographic Verification & Publisher Binding:** Packs support SHA-256 canonical digests + Ed25519 asymmetric signatures bound strictly via `TrustedKeyStore` to verified `publisher_id` identities. Hub listings undergo automated privacy & signature scanning before `VERIFIED` approval, and `QUARANTINED` / `REVOKED` packs are blocked from installation.
- **4-Tier Replication Provenance:** Separates `CALLER_ASSERTED`, `ISSUER_IDENTIFIED`, `CRYPTOGRAPHICALLY_ATTESTED`, and `INDEPENDENTLY_AUDITED` dataset attestations (`sign_replication_manifest`) with 256-bit key-scoped HMAC sample overlap (`FingerprintKeyring`).
- **API Access Control:** SHA-256 hashed `X-API-Key` authentication (fail-closed unless explicitly loopback local), RBAC (`admin`, `contributor`, `reader`), SQL-level `tenant_id` isolation, sliding-window rate limiting, and append-only audit logs.
- **Container & Static Security:** Non-root `veripattern` container user + HTTP `/health` check (`Dockerfile`), `bandit -r src -q` (`0` issues), and `ruff check src tests`.
