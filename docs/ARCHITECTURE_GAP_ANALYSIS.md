# Architecture Gap Analysis (`v0.3.0`)

## 1. Closed Audit Gaps (`v0.2.0` → `v0.3.0`)
- **Typed Evaluation & Replication Contracts:** Added `ReplicationEvidence`, `EvaluationRequest`, `DetectorCompatibilityReport`, and `PatternApplicabilityReport` across SDK, CLI (`upi validate`, `upi applicability`), and REST `/v1` API.
- **No Silent Independence Inference & Overlap Detection:** `ValidationEngine.evaluate` distinguishes `same_dataset`, `overlapping_samples`, `different_content_unverified`, and `verified_independent`; `DatasetBundle.row_fingerprints` detects overlapping observations even when hashes differ.
- **Statistical Rigor & Fisher P-Value Aggregation:** Replaced naive `np.min` across replications with Fisher/Stouffer meta-analysis + consistency checks; corrected `2 * n_pairs` hypothesis-family accounting for Pearson+Spearman discovery; eliminated Bonferroni-under-BH-label aliasing.
- **Leakage-Free Transferability & Statistical Verdicts:** Fitted feature transformers/callbacks strictly inside CV folds; added `walk_forward` and `purged_walk_forward` splits + configurable metrics (`balanced_accuracy`, `f1`, `roc_auc`, `pr_auc`, `r2`, `mae`, `rmse`); separated `positive_transfer`/`negative_transfer` (CI & p-value gated) from `neutral` and `inconclusive`.
- **Pattern DNA Coverage & Calibration:** Added `dimension_coverage`, `min_coverage_met`, `uncertainty`, per-dimension `algorithm_id`/`config_hash`, low-coverage score penalty, and `benchmark_calibration()`.
- **Pre-Ranking SQL Tenant Isolation & Streamed Size Cap:** Added `viewer_tenant_id` in SQL before ranking/pagination, streamed request-body byte limit middleware (`413`), `trusted_key_pems` configuration in `create_app`, and `/v1/patterns/{id}/evaluations`, `/replications`, `/evidence`, `/applicability`, `/scorecard`.
- **Cross-Project Reuse, TS SDK, Packaging & Benchmark Package:** Added separate `project_a_publisher` / `project_b_consumer` workflow, expanded `sdk/typescript/upi-client.ts` with Node tests, `s3` extra, automated `README.md` example test, and `benchmarks/manifest.json` + `scripts/run_reproducible_benchmarks.py`.

## 2. Remaining Architecture Gaps (Next Milestones — `v0.4+`)
- **Live Cloud Container CI:** Automated integration runs against live PostgreSQL+`pgvector`, DuckDB, and MinIO/S3 containers.
- **External Archive Benchmarking:** Full multi-dataset benchmark evaluations across external UCR Time Series Archive and OpenML-CC18 suites.
- **Production Community Hub:** Public web registry service with publisher key rotation, revocation lists, moderation workflows, and vulnerability scanning.
- **Additional Language SDKs:** Native `.NET`, `Java`, and `Rust` packages generated alongside OpenAPI and TypeScript.
