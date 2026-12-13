# Feature Support Matrix (`upi-engine v0.2.0`)

> **Transparency Notice:** Capabilities are explicitly separated by verification tier rather than conflating core tested features with optional/experimental adapters.

| Feature / Component | Status | Notes & Limitations |
|---|---|---|
| Universal Pattern Envelope (`PatternDefinition` + 8 entities) | **Beta (Tested)** | Versioned Pydantic v2 + JSON Schema + migration `1.0.0 -> 1.1.0` |
| 8-Dimension Pattern DNA | **Beta (Tested)** | Typed signatures; similarity thresholds remain heuristic unless calibrated with `LearnedSimilarityScorer` |
| Ingestion: Tabular, Time-Series, Sequential, Graph, Text, Python AST | **Beta (Tested)** | Deterministic local normalization, SHA-256 hashing, opt-in regex PII redaction |
| Ingestion & Descriptors: Image, Video, Audio, Spatial, Cross-Modal | **Experimental** | Uses lightweight gradient/FFT/energy descriptors—NOT deep neural semantic audio/video understanding |
| Discovery: Statistical (Pearson/Spearman + BH FDR, KMeans, IsolationForest) | **Beta (Tested)** | Full hypothesis-family FDR correction across pairs |
| Discovery: Temporal (Motifs, Discords, Change Points, FFT, Shapelets) | **Beta (Tested)** | Moving-block bootstrap & block-permutation validation |
| Discovery: Sequential (n-grams, State Transitions) & Graph (Triangles, Hubs) | **Beta (Tested)** | Binomial exact test for sequences; transitivity check for graphs |
| Validation: Replication, Causal Guard, Leakage Guards | **Beta (Tested)** | Blocks duplicate hashes, same-dataset-only, non-monotonic timestamps, and unverified causal claims |
| Transferability Engine | **Beta (Tested)** | Pattern-assisted feature augmentation with Nadeau-Bengio corrected t-test & negative-transfer detection |
| SQLite Registry (`SQLiteStorageBackend`) | **Beta (Tested)** | Thread-safe `RLock`, WAL mode, ranked lexical search, optional `sqlcipher3` encryption hook |
| PostgreSQL (`pgvector`), DuckDB, S3 Adapters | **Adapter (Mock-Tested)** | Implemented and unit-tested with mocks; require live service/extras (`[postgres]`, `[duckdb]`) in deployment |
| Pattern Packs (Ed25519 / HMAC-SHA256) | **Beta (Tested)** | JSON-only, full-metadata digest, mandatory signature by default, anti-rollback |
| REST API (FastAPI), CLI (`upi`), MCP Server | **Beta (Tested)** | Fail-closed auth, RBAC, tenant isolation, OpenAPI `/docs`, FastMCP tools |
| Federated DP Coordination | **Experimental** | Laplace count/rate mechanism + `PrivacyBudget`; requires secure transport & minimum cohort review |
| Remote Public Marketplace UI / `.NET`, `Java`, `Rust` SDKs | **Planned (P2/P3)** | TypeScript client exists (`sdk/typescript/upi-client.ts`); hosted hub & other language SDKs pending |
