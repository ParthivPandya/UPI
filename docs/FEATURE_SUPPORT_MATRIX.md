# Feature Support Matrix (`veripattern v0.7.0`)

> **Transparency Notice:** Capabilities are labeled honestly by actual verification tier (`Unit Tested`, `Integration Tested`, `Independently Benchmarked`, `Experimental`, `Not Implemented`). See the [Trust & Evidence Center](TRUST_AND_EVIDENCE.md) for evidence details.

| Feature / Component | Status | Notes & Limitations |
|---|---|---|
| High-Level `veripattern.analyze(...)` + Nested Fold-Local CV | **Beta (Unit Tested)** | Outer CV performs pattern discovery, selection, encoding & imputation strictly inside outer training folds (`fold_local_discovery_enforced=True`) |
| 4-Role Split Contract (`validation_data`, `replication_data`, `test_data`, `reference_data`) | **Beta (Unit Tested)** | Untouched `test_data` produces real `HoldoutEvaluationReport` metrics, bootstrap CIs & `EvaluationRecord`; `reference_data` checks overlap only |
| 4-State `LeakageAuditor` (`pass`, `warn`, `fail`, `not_evaluated`) | **Beta (Unit + Benchmark Tested)** | Tracks `checks_evaluated`, `checks_not_evaluated`, `evidence_coverage_pct`, `overall_assessment`, recursive `Pipeline` inspection, and empirical TPR/FPR |
| Group-Wise Horizon Alignment (`align_forecast_horizon`) | **Beta (Unit Tested)** | Supports panel `group_col` isolation & `rows` vs. `timedelta` lookahead with irregular cadence warnings |
| Mixed Numeric & Categorical Preprocessing (`VeriPatternTabularPreprocessor`) | **Beta (Unit Tested)** | Fold-isolated OneHot (<=20 cats) & Ordinal (>20 cats) encoding with unknown/missing handling & explicit excluded-column reporting |
| External Auditor Trust Root (`register_auditor`) | **Beta (Unit Tested)** | Key role separation, expiry, revocation, and audit-report hash binding; self-signed keys cannot attain `INDEPENDENTLY_AUDITED` |
| Portable Evidence Bundles (`veripattern evidence verify`), Firewall & Falsification | **Beta (Unit + CLI Tested)** | 14-file `veripattern-evidence/` exporter/verifier (`checksums.sha256` + Ed25519), `ValidationFirewall`, `veripattern gate`, `FalsificationEngine`, `ReplicationProgrammeRegistry` |
| `ExperimentRegistry` & ML Adapters (`sklearn`, `XGBoost`, `LightGBM`, `PyTorch`) | **Beta (Live Tested)** | Fold-isolated estimators & SQLite lineage/replay; macOS `[gbdt]` requires OpenMP (`brew install libomp`) |
| Ingestion & Discovery: Image, Video, Audio, Spatial, Multimodal | **Experimental** | Lightweight gradient, KMeans, energy, and FFT descriptors—NOT deep neural audio/video understanding |
| Federated Differential Privacy | **Experimental** | Laplace count/rate mechanism + `PrivacyBudget`; requires secure transport & cohort size review |
| SQLite WAL, DuckDB, PostgreSQL (`pgvector`) & S3 Backends | **Beta (Live CI Container-Tested)** | Verified locally and in CI (`docker-compose.backends.yml`) across CRUD, vector search, concurrency & crash recovery |
| Cross-OS & Modular Packaging (`veripattern` + extras) | **Beta (CI Tested Ubuntu/Win/macOS)** | Bare wheel (`[cli]`/`[api]`/`[ml]`/`[gbdt]` excluded) + `[all]` verified in CI on Ubuntu (`3.11–3.14`), Windows, macOS |
| Multi-Maintainer Governance, External Security Audit, OpenML-CC18/UCR Suites & Hosted Portal | **Not Implemented (`v0.8–v1.0` Roadmap)** | Single maintainer; CodeQL + `pip-audit` + CycloneDX SBOM active in CI, external third-party review pending |
