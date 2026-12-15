# Feature Support Matrix (`veripattern v0.6.1`)

> **Transparency Notice:** Capabilities are separated strictly by actual verified implementation tier so core tested features are never conflated with experimental descriptors or unbuilt external services.

| Feature / Component | Status | Notes & Limitations |
|---|---|---|
| High-Level `veripattern.analyze(...)` + `AnalysisReport` (JSON/HTML) | **Beta (Tested)** | One-call 10-check leakage audit + pattern discovery + controlled transfer evaluation + CLI `veripattern analyze` |
| 10-Point `LeakageAuditor` (`audit_leakage`) | **Beta (Tested)** | Covers target proxy, future columns/timestamps, train/test overlap, group overlap, duplicates, global scaling, pre-fit selectors, SMOTE clones, sliding windows, horizon contamination |
| `TransferabilityEngine` & Chronological CV | **Beta (Tested)** | Inside-fold `SimpleImputer` parity (`preprocessor_consistent=True`), monotonic `timestamps` validation, boundary timestamp isolation, `sliding_walk_forward`, batch BH FDR |
| 4-Tier Replication Provenance & Cryptographic Manifests | **Beta (Tested)** | `CALLER_ASSERTED`, `ISSUER_IDENTIFIED`, `CRYPTOGRAPHICALLY_ATTESTED`, `INDEPENDENTLY_AUDITED` (`sign_replication_manifest`) |
| `ExperimentRegistry` (SQLite Provenance, Lineage & Replay) | **Beta (Tested)** | Captures environment/code SHA-256, dataset-to-pattern-to-model lineage, stale-evidence detection, deterministic `replay()` |
| ML Adapters (`Scikit-learn`, `XGBoost`, `LightGBM`, `PyTorch` MLP) | **Beta (Live Tested)** | Fold-isolated estimators & pipelines; optional `Polars`/`Arrow` conversion & pipeline task hook |
| Hub Moderation Lifecycle & Compliance Exporter | **Beta (Tested)** | Local `PatternHubCatalog` moderation/quarantine state machine; non-certifying EU AI Act / GDPR evidence exporter (`export_compliance_evidence_bundle`) |
| Ingestion & Discovery: Image, Video, Audio, Spatial, Multimodal | **Experimental** | Lightweight gradient, KMeans, energy, and FFT descriptors—NOT deep neural audio/video understanding |
| Federated Differential Privacy | **Experimental** | Laplace count/rate mechanism + `PrivacyBudget`; requires secure transport & cohort size review |
| SQLite WAL & DuckDB Embedded Storage | **Beta (Live Tested)** | Thread-safe `RLock` SQLite WAL & DuckDB disk persistence + crash recovery tested locally and in CI |
| PostgreSQL (`pgvector`) & S3 Storage | **Live CI Container-Tested** | Live `pgvector/pgvector:pg16` + `adobe/s3mock` service integration in CI (`docker-compose.backends.yml`) |
| Legacy `upi` Namespace & `.upipack.json` Compatibility | **Deprecated Shim (Tested)** | `import upi` emits `DeprecationWarning` aliasing exact `veripattern` symbols; `upi` CLI alias preserved |
| Hosted Public Web Portal & `.NET` / `Java` / `Rust` Native SDKs | **Not Implemented (Roadmap)** | Local `PatternHubCatalog` & TypeScript `@veripattern/sdk` tested; public web SaaS and additional compiled language SDKs unbuilt |
