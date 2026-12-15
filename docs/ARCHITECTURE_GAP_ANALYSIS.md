# Architecture Gap Analysis (`v0.5.0` → `v0.6.1`)

**Updated:** 2026-12-15 (`veripattern v0.6.1`)  
**Repository:** `https://github.com/ParthivPandya/VeriPattern`

This document tracks the evolution from the audited `upi-engine v0.5.0` baseline into the rebranded **`VeriPattern`** (`veripattern v0.6.1`) open-source platform, recording which architectural gaps have been resolved and which remain open.

---

## 1. Confirmed `v0.5.0` Scientific & Integrity Bugs — Status: **Resolved**

1. **Inside-Fold Preprocessor Mismatch — Resolved in `v0.6.0` (`src/veripattern/transfer/engine.py`)**
   - *Prior Issue (`v0.5.0`):* Estimator features used fold-fitted `SimpleImputer(strategy="median", add_indicator=True)`, while detector inputs received naive `np.nan_to_num(..., nan=0.0)`.
   - *Resolution Implemented:* Both estimator inputs and `X_mapped` detector features now use identically fold-fitted `SimpleImputer(strategy="median")` inside each CV fold (`preprocessor_consistent=True`), regression-tested in `tests/test_v06_production_platform.py`.

2. **Walk-Forward Chronological Integrity Gap — Resolved in `v0.6.0` (`src/veripattern/transfer/engine.py`)**
   - *Prior Issue (`v0.5.0`):* `walk_forward` and `purged_walk_forward` sliced raw row order without validating chronological monotonicity, boundary timestamps, or duplicates.
   - *Resolution Implemented:* Enforced `timestamps` validation, strict monotonic ordering & boundary gap checks, `require_timestamps`, expanding/sliding `sliding_walk_forward` splits, and explicit opt-in (`allow_implicit_row_order=True`) with regression coverage.

3. **Caller-Trusted Replication Strings — Resolved in `v0.6.0` (`src/veripattern/validation/engine.py`)**
   - *Prior Issue (`v0.5.0`):* Caller-supplied strings (`"external_audit"`, `"verified_split_archive"`) could elevate replication without key-bound cryptographic proof.
   - *Resolution Implemented:* Introduced explicit 4-tier provenance (`CALLER_ASSERTED`, `ISSUER_IDENTIFIED`, `CRYPTOGRAPHICALLY_ATTESTED`, `INDEPENDENTLY_AUDITED`) backed by Ed25519 signed replication manifests (`sign_replication_manifest`, `verify_replication_manifest`) and full 10-state pattern lifecycle.

---

## 2. Product, Packaging & Infrastructure Gap Status (`v0.6.1`)

| Domain | Prior Baseline (`v0.5.0`) | Current State (`v0.6.1`) | Status |
|---|---|---|---|
| **Public Identity** | `UPI` (`upi-engine`) colliding with India's UPI payments | Rebranded **`VeriPattern`** (`veripattern`) + tested `upi` deprecation shim + `MIGRATION_GUIDE.md` | **Closed** |
| **Core Packaging Slimness** | `fastapi`, `uvicorn`, `typer`, `rich` bundled in base install | Split cleanly into core `veripattern` + optional extras (`[cli]`, `[api]`, `[postgres]`, `[duckdb]`, `[gbdt]`, `[ml]`, `[mcp]`, `[s3]`, `[docs]`, `[all]`); lazy actionable `ImportError` guards | **Closed** |
| **Cross-Platform CI Matrix** | Ubuntu-only GitHub Actions (`3.11–3.14`) | Added Ubuntu + Windows + macOS compatibility matrix including bare zero-extra wheel smoke checks (`pip install dist/*.whl`) | **Closed** |
| **Beginner UX & Diagnostics** | Manual 6-step orchestration only | One-call `veripattern.analyze(...)` + `veripattern analyze` CLI + JSON/HTML `AnalysisReport` + 10-check `LeakageAuditor` | **Closed** |
| **Experiment Provenance** | No dedicated experiment/replay store | SQLite `ExperimentRegistry` storing env/code hashes, dataset→pattern→model lineage, stale-evidence detection, `replay()` | **Closed** |
| **ML Ecosystem Adapters** | Sklearn + tensor helper + dict MLflow stub | Tested adapters for `scikit-learn`, `XGBoost`, `LightGBM`, live `PyTorch`, `Polars`, optional `MLflow`/`River`/orchestration hooks | **Closed** |
| **Docs Website & Conda Hash** | Repo markdown links + placeholder SHA-256 in `conda/meta.yaml` | MkDocs Material site (`docs.yml` -> GitHub Pages) + live PyPI sdist SHA-256 populated in `conda/meta.yaml` | **Closed** |
| **Hub Moderation & Compliance** | Basic star ratings only | Local `PatternHubCatalog` moderation lifecycle + non-certifying EU AI Act / GDPR evidence exporter | **Closed** |

---

## 3. Remaining Open Gaps & Next Milestones

These gaps are **not** claimed complete and remain tracked transparently on the roadmap:

1. **Hosted Public Pattern Hub SaaS:** Local `PatternHubCatalog`, API endpoints, and pack verification are tested, whereas a hosted multi-tenant public Hub portal does not yet exist.
2. **Compiled Native Language SDKs:** Python SDK (`veripattern`) and TypeScript SDK (`@veripattern/sdk`) are implemented and tested; native `.NET`, `Java`, and `Rust` clients consuming `PatternExecutionContract` remain unbuilt.
3. **Neural Multimodal Encoders:** Image, Video, Audio, and Spatial discovery adapters currently use lightweight `Experimental` signal/gradient descriptors rather than deep neural representation encoders.
4. **Legacy `upi-engine` PyPI Transition Upload:** Legacy `upi-engine` (`0.1.0`–`0.5.0`) remains preserved on PyPI; publishing the final `0.6.x` deprecation banner to `upi-engine` via `release.yml` requires binding `ParthivPandya/VeriPattern` (`release.yml`, env `pypi`) as a Trusted Publisher in PyPI's `upi-engine` project settings.
