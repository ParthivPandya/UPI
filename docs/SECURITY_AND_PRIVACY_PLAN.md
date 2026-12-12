# Security and Privacy Plan

## 1. Threat Model

UPI acts as shared knowledge infrastructure ingesting data, running discovery algorithms, storing pattern definitions, and distributing Pattern Packs. Key threats include:
1. **Pattern Poisoning:** Malicious or noisy submissions attempting to promote false patterns to `VERIFIED` status.
2. **Malicious Package Execution:** Untrusted `.upipack` bundles executing arbitrary Python code (e.g., via `pickle` or `eval`).
3. **Data Leakage via Patterns/Embeddings:** Raw PII or sensitive observations leaking through pattern examples, occurrences, or metadata.
4. **Unauthorized Access & Tenant Isolation:** Cross-tenant access to `PRIVATE` or `ORGANIZATION` patterns.
5. **Supply-Chain & Dependency Risks:** Vulnerable or copyleft-incompatible dependencies.

## 2. Security Controls

- **Zero Arbitrary Code Execution in Packs:** Pattern Packs serialize strictly as JSON/JSON-Schema-validated manifests + declarative detector specs. `pickle`, `marshal`, `eval`, and `exec` are strictly forbidden.
- **Package Integrity & Signatures:** Every Pattern Pack includes a SHA-256 content digest and supports HMAC-SHA256 / Ed25519 signature verification via `cryptography`.
- **Anti-Poisoning Promotion Gate:** Public or community submissions enter as `PROVISIONAL` / `CANDIDATE`. Promotion to `VERIFIED` requires passing independent statistical validation, replication thresholds, and policy checks—popularity or occurrence count alone never grants `VERIFIED`.
- **API Security:** API key authentication (`X-API-Key` hashed at rest with SHA-256 + salt), Role-Based Access Control (`admin`, `maintainer`, `contributor`, `reader`), tenant/visibility isolation (`public`, `organization`, `private`), input size/schema validation, sliding-window rate limiting, and append-only audit logging.
- **Static & Dependency Checks:** `bandit` security scanning and `ruff` linting integrated into verification.

## 3. Privacy Controls

- **Visibility Tiers:** `PUBLIC`, `ORGANIZATION`, `PRIVATE`, and `CONFIDENTIAL_EVIDENCE` (allowing shareable pattern definitions while keeping raw evidence private).
- **PII Redaction Hook:** Ingestion pipeline supports configurable regex/field-level PII masking (emails, phones, SSNs, IPs) before provenance or occurrences are stored.
- **Differential Privacy for Aggregate Metrics:** Optional Laplace mechanism for sharing aggregate occurrence counts/rates across organizations with explicit epsilon ($\epsilon$) budget tracking and documented privacy assumptions.
- **No Unverified Privacy Claims:** UPI explicitly warns that sharing raw structural or statistical signatures from small samples can leak information unless DP or aggregation thresholds are applied.
