# VeriPattern Public Trust & Evidence Center (`TRUST_AND_EVIDENCE.md`)

> **Transparency Principle:** VeriPattern remains **Beta (`0.8.x`)** until external independent maintainers, third-party security reviewers, and external scientific reviewers verify claims outside this repository. Passing checks measure behavior on documented suites—never fabricated perfection.

---

## 1. Capability Evidence & Verification Status Matrix

| Capability | Evidence Required | Current Verification Label | Observed Scope & Honest Limitations |
|---|---|---|---|
| **12-Check L1–L8 Leakage Auditor (`LeakageAuditor`, `veripattern.audit`)** | 4-state status semantics, non-linear single-feature ROC-AUC / CV depth-2 proxy check, TE/drift checks, candidate inference, OpenML & public dataset zero-false-fail checks | **Unit + External Benchmark Tested** | Caught `12/12` detectable L1–L8 literature cases (`0` false fails on `breast_cancer`, `wine`, `diabetes`, `digits`, plus live OpenML IDs `31`/`37`). **Known Miss Published:** pure multi-feature XOR interaction leakage with 0 marginal feature signal (`MISS_pure_bivariate_xor_interaction`). |
| **Scikit-Learn Pipeline Audit & Label-Permutation Backstop** | Live inspection of nested `Pipeline`/`ColumnTransformer`, parallel fold CV (`n_jobs`), pre-fit optimism gap & shuffled-label baseline | **Unit + Benchmark Tested** | Detects pre-fitted transformers/selectors and stateful memorizing transformers via `prefit_optimism_gap` + parallel null CV permutations. |
| **Holdout Reuse Tracking & Tuning Guard (`ExperimentRegistry`)** | Canonical `compute_holdout_hash` persistence & `get_holdout_reuse_report` across repeated experiments | **Unit Tested** | Warns at `>=2` reuses and fails `holdout_reuse_leakage` at `>=5` reuses by default (configurable in `veripattern.toml`). |
| **Non-Tabular Splits (`audit_text_splits`, `audit_image_splits`) & DL Callbacks** | Exact + character-shingle Jaccard near-dups for text, 64-bit `dHash` near-dups for images, subject group overlap, Lightning / HF callbacks | **Unit Tested** | Heuristic similarity metrics operate cleanly offline without GPU or neural weights; semantically paraphrased text without shared shingles requires optional semantic embedders. |
| **CI Integrations (`SARIF v2.1.0`, `veripattern.toml`, `pytest`, `pre-commit`)** | Schema-valid SARIF 2.1.0 export, auditable config suppressions (`suppressed_checks`), CLI/pytest integration | **Unit + CLI Tested** | Suppressions never erase findings—original status and user reason remain recorded in `AuditSuiteReport`. |
| **Fold-Local Nested Discovery, Horizon Alignment & 4-Role Separation** | Pattern discovery, encoding & imputation inside outer training folds; panel group horizon alignment; untouched `test_data` evaluation | **Unit Tested** | Regression-verified with future-only holdout patterns; opt-out available via `discover=False` / `--audit-only`. |
| **External Auditor Trust Root & Portable Evidence Bundles** | Key role separation (`register_auditor`), expiry/revocation, SHA-256 + Ed25519 verification (`veripattern evidence verify`) | **Unit + CLI Tested** | Signatures prove file integrity and key control, NOT independent third-party human reproduction. |
| **Transferability & Baseline Comparison** | Paired baseline vs assisted CIs, neutral/inconclusive reporting | **Unit + Multi-Dataset Benchmarked** | Shows neutral uplift on clean tabular Wine/Breast Cancer/Digits; real gain isolated on phase-shifted synthetic temporal motifs (`Plant A→C`). |
| **Security Posture** | Ruff, Bandit (`0` issues), CodeQL, `pip-audit`, CycloneDX SBOM, non-root Dockerfile | **Automated CI Scanned** | External third-party penetration test / security audit **Not Yet Completed** (`v1.0` gate). |
| **Governance & Independent Maintainers** | Multiple independent maintainers & external scientific signoff | **Not Implemented (`v1.0` Milestone)** | Single maintainer; see [MAINTAINERS.md](MAINTAINERS.md). |

---

## 2. Explicit Anti-Hype Guarantees

1. **VeriPattern does NOT guarantee higher model accuracy.** Its primary value is catching target proxies, target encoding, entity overlap, pre-fitted pipelines, holdout reuse, and negative transfer early.
2. **Every published miss is preserved honestly.** Single-feature & target-encoding checks cannot catch purely high-order multi-feature XOR interaction leakage with zero marginal signal unless models/permutations expose it (`run_permutation_test=True`).
3. **Never confuse `not_evaluated` with `pass`.** Whenever split/group/timestamp inputs are omitted, `LeakageAuditor` reports `overall_assessment="INSUFFICIENT_EVIDENCE"` and emits concrete inference suggestions where possible.
