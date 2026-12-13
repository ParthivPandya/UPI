# Changelog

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
