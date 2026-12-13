# Architecture Gap Analysis (`v0.2.0`)

## 1. Closed P0 Gaps (Resolved in `v0.2.0`)
- **FDR Gating:** `StatisticalDiscoveryAlgorithm` and `ValidationEngine.evaluate_batch` now gate discovery and validation using Benjamini-Hochberg / Bonferroni adjusted p-values (`raw_p_value`, `adjusted_p_value`, `hypothesis_count`, `fdr_accepted`).
- **Independent Replication:** `ValidationEngine` now checks `dataset_hash`, `is_independent_replication`, `shared_sample_overlap_ratio < 0.05`, and blocks duplicate dataset hashes from reaching `VERIFIED`.
- **Causal Protection:** Observational patterns cannot bypass `causation_not_assumed`; causal claims require experimental `EvidenceBundle` support.
- **Time-Series Validation:** Non-overlapping windows, moving-block bootstrap CIs, and block-permutation null tests replace IID assumptions on time-series data.
- **Pattern Pack Trust:** Full-metadata canonical digests, `TrustedKeyStore`, mandatory signatures by default (`require_signature=True`), cryptographic verification on publish, dependency semver checks, and anti-rollback protection.
- **REST API Fail-Closed Auth & Tenant Isolation:** Fails closed when `api_keys` is omitted (unless explicit `allow_unauthenticated_local=True`), enforces `_can_access` on `/contradictions`, `/compose`, `/packs`, restricts `/audit-logs` to admins, enforces 2 MB request limit, and exposes `GET /packs/{pack_id}/{version}`.
- **Benchmark Leakage:** Public Wine CV comparison discovers patterns strictly inside each training fold; few-shot benchmark separates strictly supervised (`X_few` only) from clearly labeled semi-supervised (`X_tr` unlabelled).

## 2. Remaining Architecture Gaps (Next Milestones)
- **Full Similarity Calibration:** Labelled pattern-pair calibration dataset for Pattern DNA equivalence probabilities.
- **Multi-Hop & Nonlinear Interaction Discovery:** Mutual information / distance correlation and subgroup/conditional rule mining.
- **Production Marketplace Backend:** Hosted registry service with publisher verification, moderation workflows, and version deprecation APIs.
- **Multi-Language SDKs:** Native `.NET`, `Java`, and `Rust` SDK packages generated from OpenAPI.
