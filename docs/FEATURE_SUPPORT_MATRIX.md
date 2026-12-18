# Feature Support Matrix (`veripattern v0.8.0`)

> **Transparency Notice:** Capabilities are labeled honestly by actual verification tier (`Unit Tested`, `Integration Tested`, `Benchmarked`, `Experimental`, `Not Implemented`). See the [Trust & Evidence Center](TRUST_AND_EVIDENCE.md) for evidence details.

| Feature / Component | Status | Notes & Limitations |
|---|---|---|
| Standalone `veripattern.audit` Subpackage (Datasets + `sklearn` `Pipeline`) | **Beta (Unit + Benchmark Tested)** | 12-check L1–L8 leakage suite, linear + non-linear ROC-AUC / CV depth-2 proxy check, full-data target encoding, pre-scaled inputs, inferred `groups`/`timestamps`, adversarial CV drift, and Leakly-style parallel label-permutation backstop (`n_jobs`) |
| 4-State `LeakageAuditor` (`pass`, `warn`, `fail`, `not_evaluated`) | **Beta (Unit + Benchmark Tested)** | Emits `INSUFFICIENT_EVIDENCE` on omitted inputs; recursive `Pipeline`/`ColumnTransformer` inspection, near-duplicate RMS checks, `veripattern.toml` config & audited suppressions |
| High-Level `veripattern.analyze(...)` (`discover=True/False`) | **Beta (Unit Tested)** | Outer CV performs pattern discovery, selection, encoding & imputation strictly inside training folds (`fold_local_discovery_enforced=True`); opt-out fast path via `discover=False` / `--audit-only` |
| 4-Role Split Contract & `ExperimentRegistry` Holdout Reuse Counter | **Beta (Unit Tested)** | Separates `validation_data`, `replication_data`, `test_data` (`HoldoutEvaluationReport`), and `reference_data`; flags repeated holdout hash evaluation (`holdout_reuse_leakage`) |
| Text/Image Split Checks & Framework Callbacks | **Beta (Unit Tested)** | `audit_text_splits` (shingled Jaccard + group overlap), `audit_image_splits` (64-bit `dHash` Hamming distance + group overlap), `PyTorchLightningLeakageCallback`, `HFTrainerLeakageCallback` |
| CI/CD Tooling (`SARIF v2.1.0`, `pytest` plugin, `pre-commit`, MLflow/W&B, Jupyter, Polars) | **Beta (Unit + CLI Tested)** | `veripattern audit`, `veripattern gate --format sarif`, Model Info Sheet export, `pytest11` `veripattern_audit` fixture, `.pre-commit-hooks.yaml`, `_repr_html_()` |
| Offline Purged Overlapping-Label CV, Placebos & Cross-Index Suite | **Beta (Unit + CLI Tested)** | `PurgedEmbargoedSplit`, `PlaceboValidator`, `deflated_performance_probability`, `evaluate_cross_index_transfer`, `validate_series` |
| Group-Wise Horizon Alignment & External Auditor Trust Root | **Beta (Unit Tested)** | `align_forecast_horizon` (`rows`/`timedelta`), `TrustedKeyStore.register_auditor` with expiry, revocation & audit-report hash binding |
| Portable Evidence Bundles, Validation Firewall & Falsification | **Beta (Unit + CLI Tested)** | 14-file `veripattern-evidence/` exporter/verifier (`checksums.sha256` + Ed25519), `ValidationFirewall`, `FalsificationEngine`, `ReplicationProgrammeRegistry` |
| Deep Learning / Media Discovery (Neural Image/Video/Audio Understanding) | **Experimental** | `audit_image_splits` checks split hygiene & near-duplicates; multimodal discovery descriptors remain lightweight gradient/FFT/KMeans statistics, not deep neural encoders |
| Federated Differential Privacy | **Experimental** | Laplace count/rate mechanism + `PrivacyBudget`; requires secure transport & cohort size review |
| SQLite WAL, DuckDB, PostgreSQL (`pgvector`) & S3 Backends | **Beta (Live CI Container-Tested)** | Verified locally and in CI (`docker-compose.backends.yml`) across CRUD, vector search, concurrency & crash recovery |
| Cross-OS & Modular Packaging (`veripattern` + extras) | **Beta (CI Tested Ubuntu/Win/macOS)** | Bare wheel & `[all]` verified in CI on Ubuntu (`3.11–3.14`), Windows, macOS |
| Multi-Maintainer Governance, Third-Party Security Audit & Hosted Portal | **Not Implemented (`v1.0` Gate)** | Single maintainer (`Parthiv Pandya`); CodeQL + `pip-audit` + CycloneDX SBOM active in CI, external human security/scientific audits pending |
