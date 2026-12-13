# Feature Support Matrix (`upi-engine v0.5.0`)

> **Transparency Notice:** Capabilities are separated cleanly by verification tier so core tested features are never conflated with experimental descriptors or hosted roadmap items.

| Feature / Component | Status | Notes & Limitations |
|---|---|---|
| Universal Pattern Envelope + `PatternExecutionContract` | **Beta (Tested)** | Versioned Pydantic v2 + JSON Schema + 3-part Knowledge/Detector/Evaluation contract + conformance check |
| 8-Dimension Pattern DNA | **Beta (Tested)** | `named_features`, strict `config_hash` gating (`INCOMPATIBLE_SIGNATURE`), migration adapters, `benchmark_calibration()` |
| Ingestion: Causal TS, Tabular, Sequential, Graph, Text, Code | **Beta (Tested)** | Feature/target/horizon separation, `evaluation_mode=True` raw preservation, `UPITabularPreprocessor`, 256-bit `FingerprintKeyring` |
| Ingestion & Descriptors: Image, Video, Audio, Spatial, Cross-Modal | **Experimental** | Uses lightweight gradient/FFT/energy descriptors—NOT deep neural semantic audio/video understanding |
| Universal Detector Plugins (`PatternDetector` + `DetectorRegistry`) | **Beta (Tested)** | 6-layer compatibility (units/sampling/version/schema/modality), `UnsupportedDetectorError` (no silent fallback), 1D/multi-D/windowed TS, lexical-vs-embedding semantic attribution |
| Validation: Centralized Replication Policy, Raw-P Meta-Analysis & Causal Guard | **Beta (Tested)** | `evaluate_replication_policy()` shared across SDK/API/CLI, `UNKNOWN` never coerced to `VERIFIED`, DerSimonian-Laird + Fisher/Stouffer |
| Transferability Engine & Batch FDR | **Beta (Tested)** | `evaluate_transfer_batch()` BH/Bonferroni FDR + untouched holdout verification, `METRIC_REGISTRY`, arbitrary `estimator`, inside-fold `SimpleImputer`, `walk_forward` CV |
| SQLite & DuckDB Embedded Backends | **Beta (Live Tested)** | Thread-safe `RLock` SQLite WAL & DuckDB live disk persistence + crash recovery + concurrent reads tested in CI |
| PostgreSQL (`pgvector`) & MinIO/S3 Adapters | **Live CI Container-Tested** | Live `pgvector/pgvector:pg16` + `minio/minio` service integration in CI (`tests/test_backends_integration.py`) + local `docker-compose.backends.yml` |
| Pattern Packs & Privacy/Code Safety (`Ed25519` / `HMAC-SHA256`) | **Beta (Tested)** | Strict key-to-publisher binding, `packaging.version` PEP 440/SemVer ranges/prereleases, full serialized pack privacy scan, anti-code-exec guard |
| REST API (FastAPI `/v1/...`), CLI (`upi`), MCP Server, TypeScript SDK | **Beta (Tested)** | `trusted_publishers` binding in `create_app`, fail-closed auth, RBAC, TS SDK full parity |
| Cross-Project & Multi-Repo Evidence Suites | **Beta (Tested)** | Separates `partitioned_project_reuse` (UCI BC A/B) from genuine `external_replication` (`asyncio -> email -> src/upi/`) + Wine/Digits/Diabetes |
| Federated DP Coordination | **Experimental** | Laplace count/rate mechanism + `PrivacyBudget`; requires secure transport & minimum cohort review |
| Hosted Community Hub / `.NET`, `Java`, `Rust` SDKs | **Planned (P2/P3)** | Cross-project signed packs & execution contracts tested; hosted web portal & non-Python/TS native SDKs pending |
