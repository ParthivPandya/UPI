# Feature Support Matrix (`upi-engine v0.4.0`)

> **Transparency Notice:** Capabilities are separated cleanly by verification tier so core tested features are never conflated with experimental descriptors or live-container external adapters.

| Feature / Component | Status | Notes & Limitations |
|---|---|---|
| Universal Pattern Envelope (`PatternDefinition` + 8 entities + `EvaluationRequest`/`ReplicationEvidence`) | **Beta (Tested)** | Versioned Pydantic v2 + JSON Schema + migration `1.0.0 -> 1.1.0` + `overlap_status`/`meta_analysis` |
| 8-Dimension Pattern DNA | **Beta (Tested)** | `named_features` alignment, `signature_compatibility_issues`, `dimension_coverage`, `uncertainty`, and `benchmark_calibration()` |
| Ingestion: Causal TS, Tabular, Sequential, Graph, Text, Python AST | **Beta (Tested)** | Zero `.bfill()`, monotonic `order_policy`, `missing_indicators`, keyed HMAC-SHA256 stride fingerprints, `UNKNOWN` overlap integrity |
| Ingestion & Descriptors: Image, Video, Audio, Spatial, Cross-Modal | **Experimental** | Uses lightweight gradient/FFT/energy descriptors—NOT deep neural semantic audio/video understanding |
| Universal Detector Plugins (`PatternDetector` + `DetectorRegistry`) | **Beta (Tested)** | 7 concrete detectors (`Temporal`, `Statistical`, `Sequential`, `Graph`, `Semantic`, `SoftwareAST`, `Multimodal`) backing scanner & transfer |
| Discovery: Statistical (Pearson/Spearman + BH FDR, KMeans, IsolationForest) | **Beta (Tested)** | Accounts for full `2 * n_pairs` hypothesis family across Pearson and Spearman tests |
| Discovery: Temporal (Motifs, Discords, Change Points, FFT, Shapelets) | **Beta (Tested)** | Non-overlapping windows, moving-block bootstrap CIs, and block-permutation null tests |
| Validation: 5-State Replication, Raw-P Meta-Analysis & Causal Guard | **Beta (Tested)** | Strict `INDEPENDENCE_VERIFIED` policy, DerSimonian-Laird + raw-p Fisher/Stouffer, dependence penalty, directional & experimental causal gates |
| Transferability Engine | **Beta (Tested)** | Metric registry (zero silent fallback), multiclass PR-AUC/Brier, scale-normalized MAE/RMSE margins, inside-fold imputer, arbitrary `estimator`, `walk_forward`/`purged_walk_forward` CV |
| SQLite Registry (`SQLiteStorageBackend`) | **Beta (Tested)** | Thread-safe `RLock`, WAL mode, SQL `viewer_tenant_id` filtering before ranked search, `sqlcipher3` encryption hook |
| PostgreSQL (`pgvector`), DuckDB, S3 Adapters | **Adapter (`boto3` Stubber / Mock-Tested)** | `S3ObjectStorageAdapter` tested with `botocore.stub.Stubber` (`[s3]`); `[postgres]` & `[duckdb]` require live service in production |
| Pattern Packs & Privacy Policy (Ed25519 / HMAC-SHA256) | **Beta (Tested)** | Public `row_fingerprints` stripping, secret/PII scanner (`PrivacyPolicy`), key pinning (`pinned_key_fingerprint`), rotation & revocation |
| REST API (FastAPI `/v1/...`), CLI (`upi`), MCP Server, TypeScript SDK | **Beta (Tested)** | Fail-closed auth, RBAC, streamed body limit, Node-tested TypeScript client incl. `scanOccurrences`, `analyzeContradiction`, `composePatterns` |
| Cross-Project Workflow & Multi-Dataset Benchmarks | **Beta (Tested)** | Verified UCI Breast Cancer (`RandomForestClassifier`), UCI Wine, UCI Digits, UPI Source AST Audit + synthetic industrial walk-forward ablations |
| Federated DP Coordination | **Experimental** | Laplace count/rate mechanism + `PrivacyBudget`; requires secure transport & minimum cohort review |
| Hosted Community Hub / `.NET`, `Java`, `Rust` SDKs | **Planned (P2/P3)** | Local/directory signed packs tested end-to-end (`examples/cross_project_workflow/`); hosted portal pending |
