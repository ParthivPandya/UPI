# Project Baseline Audit (`UPI v0.5.0` → `VeriPattern`)

**Audit Date:** 2026-12-14  
**Repository Inspected:** `https://github.com/ParthivPandya/UPI` (`HEAD` at commit `5eeb730`, tag `v0.5.0`)  
**Audited PyPI Distribution:** `upi-engine` (`0.1.0` through `0.5.0` live on PyPI)

---

## 1. Executive Summary

At baseline `v0.5.0`, the repository has a substantial local-first Python architecture (`PatternEngine`, Universal Pattern Envelope models, 8-dimension Pattern DNA, pluggable discovery across 9 algorithms, Benjamini-Hochberg FDR validation, transferability evaluation, drift/evolution monitors, SQLite/DuckDB/PostgreSQL/S3 storage adapters, Ed25519 Pattern Packs, FastAPI REST API, Typer CLI, FastMCP server, and TypeScript SDK).

Live local verification executed on **2026-12-14** established:
- **`pytest -q`:** 66 test items collected — **64 passed, 2 skipped** (`tests/test_backends_integration.py` Postgres+`pgvector` and live S3 tests skipped locally because `UPI_TEST_POSTGRES_DSN` / `UPI_TEST_S3_ENDPOINT` containers are not active on the workstation).
- **`ruff check src tests`:** All checks passed (0 lint errors).
- **`bandit -r src -q`:** Exited `0` (0 security findings).
- **TypeScript SDK (`node --experimental-strip-types --test sdk/typescript/upi-client.test.mjs`):** `1/1` passed.

Despite a strong core foundation, inspection of source files verified **three real scientific/engineering bugs**, **significant product/UX gaps**, **stale metadata mismatches**, and an **international brand collision** (`UPI`) that motivate the evolution to **VeriPattern**.

---

## 2. Verification of Historical Audit Leads (Observed in Source)

| Historical Lead | Verified Status | Exact Source Evidence |
|---|---|---|
| Missing `label_binarize` import in `TransferabilityEngine` | **Already Fixed** | Imported on `src/upi/transfer/engine.py#L27` and tested in `tests/test_v05_fourth_audit_acceptance.py` via `load_digits` multiclass `pr_auc` / `brier`. |
| Inconsistent version numbers | **Partially True (Mismatch Found)** | Python package, `pyproject.toml`, `CHANGELOG.md`, `benchmarks/manifest.json` all say `0.5.0`, **but `sdk/typescript/package.json` still says `"version": "0.3.0"`**. |
| Inconsistent preprocessing between detector & model | **CONFIRMED BUG** | In `src/upi/transfer/engine.py#L480-L491`, when `has_nan` is `True`, estimator features receive `SimpleImputer(strategy="median", add_indicator=True)`, whereas `X_map_tr`/`X_map_te` receive `np.nan_to_num(X_mapped[...], nan=0.0)`. |
| Walk-forward relying on raw row order without checking timestamps | **CONFIRMED BUG** | In `src/upi/transfer/engine.py#L228-L244`, `TransferabilityEngine._build_splits()` slices `TimeSeriesSplit` directly on row indices without requiring or validating `timestamps` monotonicity or duplicates. |
| Replication trusting caller-provided metadata strings | **CONFIRMED GAP** | In `src/upi/validation/engine.py#L180-L215`, `independence_method in ("verified_split_archive", "external_audit")` bypasses `UNKNOWN` key overlap without cryptographic manifest signing or trusted auditor identity checks. |
| CI not testing advertised database integrations | **Fixed for CI, Blocked Locally** | `.github/workflows/ci.yml#L63-L117` runs live `pgvector/pgvector:pg16` + `adobe/s3mock` containers and DuckDB tests; local Windows runs skip Postgres/S3 unless Docker env vars are set. |
| Benchmarks overly tied to small/synthetic examples | **Partially True** | Baseline runs 4 bundled sklearn datasets (`wine`, `breast_cancer`, `diabetes`, `digits`) + external stdlib AST reuse (`asyncio -> email -> src/upi/`), **but lacks** head-to-head `XGBoost`/`LightGBM`/manual-FE/MLP benchmarks, public-data case studies, and multi-seed peak memory baselines. |
| Experiment provenance & replay missing | **CONFIRMED GAP** | Evaluations store `EvaluationRecord`, but no `ExperimentRegistry` captures git/code hashes, installed package versions, seed replay, or stale-evidence invalidation. |
| Feature matrix vs. actual implementation gap | **Improved, Remaining Gaps** | Image/Video/Audio/Spatial discovery (`src/upi/discovery/multimodal.py`) uses lightweight KMeans/gradient/FFT descriptors (`Experimental`); hosted community Hub moderation workflows, Conda recipe, and native `.NET`/`Java`/`Rust` SDKs do not exist yet. |

---

## 3. Repository Component Inventory

- **Core Models & Semantics:** `src/upi/core/{models.py, migrations.py, serialization.py}`
- **DNA & Similarity:** `src/upi/dna/{models.py, engine.py, similarity.py}`
- **Ingestion & Privacy:** `src/upi/ingestion/engine.py`, `src/upi/privacy/{policy.py, dp.py, federated.py}`
- **Discovery & Detectors:** `src/upi/discovery/*.py` (9 registered plugins + `NoveltyDetector`), `src/upi/detectors/{base.py, plugins.py, registry.py}`
- **Validation, Transfer, Drift, Evolution:** `src/upi/{validation, transfer, drift, evolution, contradiction, composition, explanation, matching}/engine.py`
- **Storage & Packs:** `src/upi/storage/{base, sqlite_backend, duckdb_backend, postgres_backend, s3_adapter}.py`, `src/upi/packs/manager.py`
- **Ecosystem & Interfaces:** `src/upi/adapters/{integrations, stream_and_ts, datasets}.py`, `src/upi/sdk/{engine, async_engine}.py`, `src/upi/api/app.py`, `src/upi/cli/main.py`, `src/upi/mcp/server.py`, `src/upi/ui/explorer.py`, `sdk/typescript/upi-client.ts`
- **Infrastructure:** `pyproject.toml`, `Dockerfile`, `docker-compose.yml`, `docker-compose.backends.yml`, `.github/workflows/{ci.yml, release.yml}`, `packs/*.upipack.json`

---

## 4. Packaging & Security Baseline Notes

- `Dockerfile` currently installs `-e .`, runs as `root`, and defines no `HEALTHCHECK`.
- Optional dependencies installed on workstation: `scikit-learn`, `xgboost`, `lightgbm`, `torch`, `pyarrow`, `duckdb`, `psycopg2`, `boto3`, `fastapi`, `typer`. Absent optional packages: `mlflow`, `polars`, `river`, `tsfresh`, `flaml`, `openml`.
- All phase deliverables (`CURRENT_CAPABILITY_MATRIX.md`, `ARCHITECTURE_GAP_ANALYSIS.md`, `TECHNICAL_DEBT_REGISTER.md`, `RELEASE_AND_VERSION_AUDIT.md`, `BRAND_NAME_DECISION.md`, `REBRANDING_MIGRATION_PLAN.md`, `IMPLEMENTATION_ROADMAP.md`) are completed prior to source code modifications.
