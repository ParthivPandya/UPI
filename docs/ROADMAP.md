# VeriPattern Roadmap

- **Phase 1 — Core Pattern Infrastructure (Implemented):** Universal Pattern Envelope, Pattern DNA (8 signatures), SQLite WAL Registry, Pluggable Ingestion & Discovery Engine, Python SDK, Automated Tests.
- **Phase 2 — Scientific Validation & Security (Implemented):** Validation Engine (block bootstrap/permutation, BH FDR across full hypothesis family, causal claim gates), 10-Check `LeakageAuditor`, 4-Tier Cryptographic Replication Attestation, Contradiction & Composition Grammar, Transferability & Negative-Transfer Evaluation, Signed `.vpack.json` Pattern Packs.
- **Phase 3 — Rebrand, Developer UX & Cross-OS Distribution (Implemented in `v0.6.x`):**
  - Rebrand to **VeriPattern** (`veripattern`) with tested `upi` deprecation shim and `@veripattern/sdk` TypeScript client.
  - One-call `veripattern.analyze(...)` API & CLI, SQLite `ExperimentRegistry`, live `XGBoost`/`LightGBM`/`PyTorch` adapters, hardened non-root `Dockerfile`, `conda/meta.yaml`, and lean optional extras (`[cli]`, `[api]`, `[postgres]`, `[duckdb]`, `[gbdt]`, `[ml]`, `[mcp]`, `[s3]`, `[docs]`, `[all]`).
  - Cross-OS CI matrix (`ubuntu-latest`, `windows-latest`, `macos-latest`) + MkDocs Material documentation site.
- **P3 / v0.8–v1.0 Ecosystem Milestones:** Full external OpenML-CC18/UCR/AutoML/tsfresh benchmark runs, `1M–10M` scale stress suites, hosted public Pattern Hub web service, native `.NET` / `Java` / `Rust` SDKs, neural multimodal encoders, multi-maintainer governance, and external scientific/security audits.
