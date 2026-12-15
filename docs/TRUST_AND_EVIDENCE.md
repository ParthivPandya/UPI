# VeriPattern Public Trust & Evidence Center (`TRUST_AND_EVIDENCE.md`)

> **Transparency Principle:** VeriPattern remains **Beta (`0.7.x`)** until external independent maintainers, third-party security reviewers, and external scientific reviewers verify claims outside this repository. Passing checks measure behavior on documented suites—never fabricated perfection.

---

## 1. Capability Evidence & Verification Status Matrix

| Capability | Evidence Required | Current Verification Label | Observed Scope & Honest Limitations |
|---|---|---|---|
| **10-Point Leakage Auditor (`LeakageAuditor`)** | 4-state status semantics (`pass`, `warn`, `fail`, `not_evaluated`), TPR/FPR calibration, nested Pipeline inspection | **Unit Tested + Empirical Leakage Benchmark** | Empirical synthetic traps + clean negative controls measured in `run_leakage_auditor_benchmark()`; heuristic checks detect known leakage patterns—cannot prove absence of all leakage. |
| **Fold-Local Nested Discovery (`evaluate_nested_transfer`)** | Pattern discovery, selection, categorical encoding & imputation strictly inside outer CV training folds | **Unit Tested** | Regression-verified with future-only holdout patterns (training folds do not discover or exploit held-out future patterns). |
| **Untouched Holdout Evaluation (`test_data` / `HoldoutEvaluationReport`)** | Separated `validation_data`, `replication_data`, `test_data`, `reference_data` producing real metrics & bootstrap CIs | **Unit Tested** | Requires caller-supplied `test_data` with target labels to emit holdout metrics and `EvaluationRecord`. |
| **Group-Wise Horizon Alignment (`align_forecast_horizon`)** | Per-entity chronological horizon shifting without cross-group contamination | **Unit Tested** | Supports `rows` and `timedelta` lookahead; emits irregular-interval warning when row shifts span varying cadences. |
| **External Auditor Trust Root (`TrustedKeyStore.register_auditor`)** | Explicit auditor key role (`independent_auditor`), expiry, revocation, audit-report hash binding | **Unit Tested (Local Store)** | `sign_replication_manifest` never self-grants `INDEPENDENTLY_AUDITED`; external third-party PKI federation unbuilt. |
| **Categorical & Mixed Tabular Support (`VeriPatternTabularPreprocessor`)** | Fold-isolated OneHot/Ordinal encoding + unknown/missing handling + explicit excluded-column reporting | **Unit Tested + Benchmark Tested** | Handles mixed tabular + unseen holdout categories inside CV; raw free-text NLP embeddings not enabled by default. |
| **Transferability & Baseline Comparison** | Paired baseline vs. assisted CIs, negative-transfer warnings, honest neutral/inconclusive reporting | **Unit Tested + Internal Multi-Dataset Benchmarked** | Shows no uplift on clean UCI Wine (`~115x` latency cost); real gain isolated on phase-shifted temporal motifs. |
| **Portable Evidence Bundles (`veripattern evidence verify`)** | Complete 14-file `veripattern-evidence/` directory, SHA-256 checksums, optional Ed25519 signature | **Unit Tested + CLI Tested** | Checksums and signatures prove file integrity and signer key control, NOT independent scientific reproduction. |
| **Reproducibility & Lineage (`ExperimentRegistry`)** | Python/package versions, code SHA-256, seed replay, stale-evidence detection | **Unit Tested** | Replays identical code & data reliably locally; full container OS image pinning is external. |
| **Security Posture** | Ruff, Bandit (`0` issues), CodeQL, `pip-audit`, CycloneDX SBOM, non-root Dockerfile, Ed25519 packs | **Automated CI Scanned** | External third-party penetration test / security audit **Not Yet Completed** (`v1.0` gate). |
| **Offline Purged Label-Span CV, Placebos & Cross-Index Suite** | `PurgedEmbargoedSplit` (`label_end_times`), `PlaceboValidator` (shuffled/time-shifted/random-entry), `deflated_performance_probability`, `evaluate_cross_index_transfer`, `validate_series` | **Unit Tested** | Lightweight 100% offline (`numpy`/`pandas`/`scipy`/`scikit-learn` only); zero network calls or heavy optional dependencies. |
| **Throughput & Row Scale** | Chunked streaming + 256-bit HMAC fingerprinting across `10k -> 100k` (+ on-demand `1M`) rows | **Integrated Benchmark Tested** | Local single-node CPU streaming measured up to `100k` in CI and `1M` via `--include-1m`. |
| **Cross-OS & Python Matrix** | Automated bare-core zero-extra wheel + `[all]` extras testing on Ubuntu (`3.11–3.14`), Windows, macOS | **CI Matrix Tested** | Verified via GitHub Actions `ci.yml`; macOS `[gbdt]` requires OpenMP (`brew install libomp`). |
| **Storage Backends (`SQLite`, `DuckDB`, `PostgreSQL+pgvector`, `S3`)** | Live container CRUD, vector similarity search, concurrent reads, and S3 mock/HTTP integration | **Live CI Container-Tested** | Multi-node distributed clustering and petabyte sharding **Not Implemented**. |
| **Governance & Independent Maintainers** | Multiple independent maintainers & external scientific/security signoff | **Not Implemented (`v1.0` Milestone)** | Currently single maintainer; see [MAINTAINERS.md](MAINTAINERS.md). |
| **Hosted Multi-Tenant Pattern Hub Portal & `.NET`/`Java`/`Rust` SDKs** | Managed web SaaS & compiled native language clients | **Not Implemented (Roadmap)** | Local `PatternHubCatalog`, REST API, FastMCP, and `@veripattern/sdk` TypeScript client implemented cleanly. |

---

## 2. Explicit Anti-Hype Guarantees

1. **VeriPattern does NOT guarantee higher model accuracy.** Its primary value is exposing data leakage, verifying independent replications, preventing negative transfer, and halting fragile pipelines before deployment.
2. **Valid checksums do NOT equal scientific reproduction.** Use `veripattern evidence verify` to verify bundle completeness/integrity, then independently re-run `ExperimentRegistry.replay()` on separate data.
3. **Never confuse `not_evaluated` with `pass`.** When `groups`, `timestamps`, `test_data`, `preprocessors`, `feature_selectors`, or `forecast_horizon` are omitted, `LeakageAuditor` reports `overall_assessment="INSUFFICIENT_EVIDENCE"`.
