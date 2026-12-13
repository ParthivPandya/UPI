# Architecture Gap Analysis (`v0.4.0`)

## 1. Closed Third-Audit Gaps (`v0.3.0` → `v0.4.0`)
- **Causal Zero-Future-Leakage Ingestion:** Removed `.bfill()`, preserved `timestamps` + `timezone` + `timestamps_monotonic` with configurable `order_policy` (`preserve`/`sort`/`reject`), emitted `missing_indicators`, and moved tabular imputation strictly inside CV folds (`SimpleImputer(strategy="median", add_indicator=True)`).
- **Strict 5-State Replication Trust & Privacy-Preserving Unknown Overlap:** Replaced boolean self-declared promotion with `INDEPENDENCE_VERIFIED` policy enforcement (`ASSERTED_INDEPENDENT` stays `PRELIMINARY`); added keyed HMAC-SHA256 uniform-stride fingerprints and explicit `overlap_status="UNKNOWN"` (`ratio=None`, never coerced to `0.0`).
- **Meta-Analysis Methodological Hygiene:** Combined strictly raw unadjusted p-values in Fisher/Stouffer synthesis, added DerSimonian–Laird random-effects pooling (`heterogeneity_i2`), penalized repeated-source dependence (`dependent_studies_detected`), and gated opposing study directions (`contradictory_effect_directions`).
- **Metric Registry, Multiclass Brier/PR-AUC & Arbitrary Estimators:** Rejected unsupported metric/task combinations loudly (zero fallback to accuracy), implemented binary + multiclass `brier` and `pr_auc`, added target-scale normalized MAE/RMSE equivalence margins, and supported arbitrary `estimator` / `estimator_factory` plus `strict_task_type`.
- **Universal Detector Plugin Architecture & Named Pattern DNA:** Built `PatternDetector` ABC, `DetectorRegistry`, and 7 domain/modality detectors (`src/upi/detectors/`); delegated `OccurrenceScanner` and `TransferabilityEngine` to `DetectorRegistry`; aligned `PatternDNA` features by semantic name and checked algorithm/version compatibility before vector comparison.
- **Pack Privacy Scrubbing & Key Lifecycle Governance:** Stripped `row_fingerprints` from exported `PUBLIC` packs, added secret/PII scanning (`PrivacyPolicy`), and added publisher pinning (`pinned_key_fingerprint`), rotation (`rotate_publisher_key`), and revocation (`revoke_key`) to `TrustedKeyStore`.
- **Real Multi-Dataset Benchmarks, TypeScript Parity & Boto3 S3 Verification:** Upgraded Project A → B workflow with real UCI Breast Cancer clinical cohorts + `RandomForestClassifier`, added UCI Wine / Breast Cancer / Digits / Source AST benchmarks, added TS `scanOccurrences`/`analyzeContradiction`/`composePatterns`, and tested `S3ObjectStorageAdapter` using `botocore.stub.Stubber`.

## 2. Remaining Architecture Gaps (External Infrastructure & P2 Roadmap)
- **Live Cloud Container CI:** Automated integration runs against live external PostgreSQL+`pgvector`, DuckDB, and MinIO/S3 server containers (currently verified via mock/Stubber adapters).
- **External Large-Scale Archive Benchmarking:** Automated download/evaluation runners against external UCR Time Series Archive (128 datasets) and OpenML-CC18 suites.
- **Production Community Hub:** Hosted web registry UI & HTTP distribution service beyond local/S3 `TrustedKeyStore` pack directories.
- **Additional Language SDKs:** Native `.NET`, `Java`, and `Rust` packages alongside Python and TypeScript.
