# Feature Support Matrix (`upi-engine v0.3.0`)

> **Transparency Notice:** Capabilities are separated cleanly by verification tier so core tested features are never conflated with experimental descriptors or mock-tested adapters.

| Feature / Component | Status | Notes & Limitations |
|---|---|---|
| Universal Pattern Envelope (`PatternDefinition` + 8 entities + `EvaluationRequest`/`ReplicationEvidence`) | **Beta (Tested)** | Versioned Pydantic v2 + JSON Schema + migration `1.0.0 -> 1.1.0` |
| 8-Dimension Pattern DNA | **Beta (Tested)** | Includes `dimension_coverage`, `uncertainty`, algorithm/config metadata, and `benchmark_calibration()` |
| Ingestion: Tabular, Time-Series, Sequential, Graph, Text, Python AST | **Beta (Tested)** | Deterministic local normalization, SHA-256 hashing, `row_fingerprints` overlap check, opt-in PII redaction |
| Ingestion & Descriptors: Image, Video, Audio, Spatial, Cross-Modal | **Experimental** | Uses lightweight gradient/FFT/energy descriptors—NOT deep neural semantic audio/video understanding |
| Discovery: Statistical (Pearson/Spearman + BH FDR, KMeans, IsolationForest) | **Beta (Tested)** | Accounts for full `2 * n_pairs` hypothesis family across Pearson and Spearman tests |
| Discovery: Temporal (Motifs, Discords, Change Points, FFT, Shapelets) | **Beta (Tested)** | Non-overlapping windows, moving-block bootstrap CIs, and block-permutation null tests |
| Discovery: Sequential (n-grams, State Transitions) & Graph (Triangles, Hubs) | **Beta (Tested)** | Binomial exact test for sequences; transitivity check for graphs |
| Validation: Replication, Fisher/Stouffer Aggregation, Causal Guard | **Beta (Tested)** | Requires explicit independence declaration + non-overlapping hashes/rows; experimental gate for causal claims |
| Transferability Engine | **Beta (Tested)** | Fold-isolated fitting, `walk_forward` & `purged_walk_forward` CV, CI/p-value gated verdicts (`positive`/`negative`/`neutral`/`inconclusive`) |
| SQLite Registry (`SQLiteStorageBackend`) | **Beta (Tested)** | Thread-safe `RLock`, WAL mode, SQL `viewer_tenant_id` filtering before ranked search, `sqlcipher3` encryption hook |
| PostgreSQL (`pgvector`), DuckDB, S3 Adapters | **Adapter (Mock-Tested)** | Optional `[postgres]`, `[duckdb]`, `[s3]` extras declared in `pyproject.toml`; require live service in production |
| Pattern Packs (Ed25519 / HMAC-SHA256) | **Beta (Tested)** | JSON-only, full-metadata digest, mandatory signature by default, `TrustedKeyStore`, anti-rollback |
| REST API (FastAPI `/v1/...`), CLI (`upi`), MCP Server, TypeScript SDK | **Beta (Tested)** | Fail-closed auth, RBAC, streamed body limit, Node-tested TypeScript client (`sdk/typescript/upi-client.ts`) |
| Federated DP Coordination | **Experimental** | Laplace count/rate mechanism + `PrivacyBudget`; requires secure transport & minimum cohort review |
| Hosted Community Hub / `.NET`, `Java`, `Rust` SDKs | **Planned (P2/P3)** | Cross-project pack exchange workflow tested locally (`examples/cross_project_workflow/`); hosted portal pending |
