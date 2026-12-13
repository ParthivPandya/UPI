# Changelog

## [0.3.0] - 2026-12-13
### Second Audit Resolution, Cross-Project Reuse & SDK Parity
- **Typed Evaluation & Replication Contracts:** Added `ReplicationEvidence`, `EvaluationRequest`, `DetectorCompatibilityReport`, `PatternApplicabilityReport`, and dataset `row_fingerprints` overlap detection (`compute_sample_overlap_ratio`) across SDK, CLI (`upi validate`, `upi applicability`), and REST API.
- **No Silent Independence Inference:** `ValidationEngine.evaluate` distinguishes `same_dataset`, `overlapping_samples`, `different_content_unverified`, and `verified_independent`, never inferring independence from differing hashes alone.
- **Statistical Rigor & Fisher P-Value Aggregation:** Replaced `np.min` across replications with Fisher/Stouffer meta-analysis plus consistency gating; corrected Pearson+Spearman hypothesis-family accounting (`2 * n_pairs`); prevented mislabeling single-hypothesis Bonferroni bounds as `benjamini_hochberg`.
- **Fold-Isolated Transferability & Time-Series CV:** Moved feature computation (`pattern_feature_transformer` / `pattern_feature_fn`) strictly inside CV folds; added `walk_forward`, `purged_walk_forward` (purge/embargo), configurable metrics (`balanced_accuracy`, `f1`, `roc_auc`, `pr_auc`, `r2`, `mae`, `rmse`), input validation, and statistically gated verdicts (`positive_transfer`, `negative_transfer`, `neutral`, `inconclusive`).
- **Pattern DNA Coverage & Calibration:** Added `dimension_coverage`, `min_coverage_met`, `uncertainty`, signature `algorithm_id`/`config_hash`, coverage penalty, and `benchmark_calibration()`.
- **REST API `/v1` Endpoints & SQL Tenant Isolation:** Added `/v1/patterns/{id}/evaluations`, `/replications`, `/evidence`, `/applicability`, `/scorecard`; enforced `viewer_tenant_id` in SQL BEFORE ranking/pagination; added streamed request-body size checks and `trusted_key_pems` configuration in `create_app`.
- **End-to-End Two-Project Workflow & Tooling:** Added standalone `examples/cross_project_workflow/` (`project_a_publisher` → signed pack → `project_b_consumer`), expanded TypeScript SDK (`sdk/typescript/upi-client.ts` with tests), standalone benchmark/ablation runner (`scripts/run_reproducible_benchmarks.py` + `benchmarks/manifest.json`), `README.md` snippet execution test, and `s3` optional extra.

## [0.2.0] - 2026-12-13
### Security & Scientific Correctness (P0 Hardening)
- **FDR Gating:** `StatisticalDiscoveryAlgorithm` and `ValidationEngine.evaluate_batch` enforce Benjamini-Hochberg / Bonferroni multiple-testing correction across all candidate hypotheses and record `raw_p_value`, `adjusted_p_value`, `hypothesis_count`, and `fdr_accepted`.
- **Independent Replication:** `ValidationEngine` enforces distinct `dataset_id`, distinct `dataset_hash`, `shared_sample_overlap_ratio < 0.05`, and explicit replication metadata before granting `VERIFIED`.
- **Causal-Claim Guard:** `is_eligible` and `VERIFIED` explicitly reject `is_causal_claim=True` / `CAUSAL_HYPOTHESIS` patterns lacking experimental/randomized evidence (`EvidenceClassification`).
- **Time-Series Statistics:** Moving-block bootstrap CIs, dependence-preserving block permutations, non-overlapping windows, Spearman validation parity, and optional `group_column` cluster bootstrap.
- **Pattern Pack Trust:** Canonical digest covers all metadata (`author`, `license`, `dependencies`, `name`, `description`, `signing_key_id`), added `TrustedKeyStore`, `require_signature=True` default on install/publish/update, cryptographic verification on publish, semver dependency checks, and anti-rollback protection.
- **REST API Security:** Fail-closed authentication when `api_keys` is omitted (`allow_unauthenticated_local` opt-in for loopback), tenant/RBAC enforcement on `/contradictions`, `/compose`, `/packs`, `/audit-logs`, 2 MB request-size middleware, bounded rate-limit map, and `GET /packs/{pack_id}/{version}` + `GET /patterns/{id}/scorecard`.
- **Leakage-Free Benchmarks:** Public Wine CV benchmark runs pattern discovery strictly inside each training fold across multiple seeds; few-shot separates strictly supervised (`X_few`) from labeled semi-supervised (`X_tr`).
- **Search, Transfer, Sklearn & Scorecard:** Added SQL-side ranked lexical search (`search_patterns_ranked`), Nadeau-Bengio corrected t-test + explicit `task_type` in `TransferabilityEngine`, `get_feature_names_out()` on `UPIPatternFeatureTransformer`, and `PatternScorecard`.

## [0.1.0] - 2026-12-12
- Initial public release of Universal Pattern Intelligence (`upi-engine`) on GitHub and PyPI.
