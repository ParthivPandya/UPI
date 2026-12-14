# Implementation Roadmap (`VeriPattern` / Rebranded from `UPI`)

## Phase 0 — Complete Baseline Audit & Rebrand Plan *(Done)*
- Verify code state vs. historical audit leads (`PROJECT_BASELINE_AUDIT.md`, `CURRENT_CAPABILITY_MATRIX.md`, `TECHNICAL_DEBT_REGISTER.md`, `RELEASE_AND_VERSION_AUDIT.md`).
- Conduct registry/search availability research and select **`VeriPattern`** (`BRAND_NAME_DECISION.md`, `REBRANDING_MIGRATION_PLAN.md`).

## Phase 1 — Rebrand to `VeriPattern` with Compatibility Shim
- Rename primary package `src/upi/` → `src/veripattern/`, CLI `upi` → `veripattern`, distribution `upi-engine` → `veripattern`, TypeScript SDK `@upi-engine/client` → `@veripattern/sdk`, pack extension `.vpack.json`.
- Maintain thin tested `src/upi/` deprecation shim + `upi` console alias + `.upipack.json` backward compatibility.
- Update `pyproject.toml`, `sdk/typescript/`, `Dockerfile` (non-root + healthcheck), `docker-compose*`, `conda/meta.yaml`, CI/release workflows, `docs/MIGRATION_GUIDE.md`, and `docs/MANUAL_REBRANDING_ACTIONS.md`.

## Phase 2 & 4 — Core ML Validation Correctness & Leakage Detection
- Fix `TransferabilityEngine` inside-fold imputer mismatch (`X_mapped` uses fold median imputation matching estimator features).
- Enforce `timestamps` chronological checks, monotonicity, duplicate detection, and sliding vs. expanding window options in `walk_forward` / `purged_walk_forward` CV.
- Build comprehensive `LeakageAuditor` (`Target`, `Future`, `Train/Test Overlap`, `Group`, `Duplicate`, `Preprocessing`, `Feature-Selection`, `Oversampling`, `Rolling-Window`, `Forecast-Horizon` checks).

## Phase 5 — Attested Replication Tiers & Explicit Lifecycle
- Implement 4-tier replication attestation (`CALLER_ASSERTED`, `ISSUER_IDENTIFIED`, `CRYPTOGRAPHICALLY_ATTESTED`, `INDEPENDENTLY_AUDITED`) with Ed25519 dataset manifest signing.
- Support explicit lifecycle states (`DISCOVERED`, `CANDIDATE`, `EVALUATED`, `REPLICATED`, `VERIFIED`, `CONTEXTUAL`, `DEPRECATED`, `REJECTED`, `CONTRADICTED`, `REVALIDATION_REQUIRED`).

## Phase 3, 6 & 7 — Developer UX, Simple API & Experiment Registry
- Launch top-level `veripattern.analyze(...)` and `veripattern analyze` CLI command delivering JSON/HTML/plain-language tabular & time-series audit + pattern validation + transferability reports.
- Build SQLite-backed `ExperimentRegistry` for provenance tracking (code hash, package versions, seeds), deterministic replay, dataset-to-pattern-to-model lineage, and stale-evidence revalidation detection.

## Phase 8 — Ecosystem Integrations
- Provide tested first-class adapters for `Scikit-learn`, `XGBoost`, `LightGBM`, live `PyTorch`, `Polars` (optional), and `MLflow` / pipeline hooks while cleanly isolating Model artifacts from Pattern knowledge.

## Phase 9–17 — Benchmarks, Scale, Governance, Compliance & CI/CD
- Expand reproducible benchmark suite (`scikit-learn`, `XGBoost`, `LightGBM`, `MLP`, manual FE baselines, peak memory, calibration, scale tests) with results archived in `benchmarks/results/` and `docs/COMPETITIVE_BENCHMARK_REPORT.md`.
- Write 4 real public-data pilot case studies (`docs/CASE_STUDIES.md`), non-certifying compliance evidence exporter (`veripattern.privacy.compliance`), Hub moderation state machine, `MAINTAINERS.md`, release checklist, and research paper draft (`docs/PAPER.md`).
- Configure modular PR/Main/Benchmark/Release workflows and complete final verification across Python `3.11–3.14` CI targets & TypeScript SDK.
