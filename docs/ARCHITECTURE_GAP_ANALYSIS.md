# Architecture Gap Analysis (`v0.5.0` → Target Production Product)

**Audit Date:** 2026-12-14

This analysis contrasts the verified capabilities in `upi-engine v0.5.0` against the target open-source product specification (**VeriPattern**: leakage-free validation, independent replication, transferability checks, and universal pattern knowledge infrastructure).

---

## 1. Confirmed Bugs & Scientific Integrity Gaps Requiring Immediate Code Fixes

1. **Inside-Fold Preprocessor Mismatch (`src/upi/transfer/engine.py#L480-L491`)**
   - *Observed:* When `has_nan` is `True`, estimator features receive `SimpleImputer(strategy="median", add_indicator=True)`, while detector inputs `X_map_tr`/`X_map_te` receive `np.nan_to_num(X_mapped[...], nan=0.0)`. Zero-filling detector inputs diverges from median-imputed estimator inputs and distorts threshold/z-score detectors.
   - *Target Fix:* Apply fold-fitted median imputation identically to `X_mapped` before passing to `detector.fit`/`transform`.

2. **Walk-Forward Chronological Integrity Gap (`src/upi/transfer/engine.py#L228-L244`)**
   - *Observed:* `walk_forward` and `purged_walk_forward` pass array length directly to `TimeSeriesSplit` assuming row order is chronological, with no `timestamps` parameter check, monotonicity assertion, duplicate timestamp check, or expanding-vs-sliding option.
   - *Target Fix:* Enforce optional strict `timestamps` validation (rejecting unsorted/non-monotonic timestamps unless explicit sorting or `allow_implicit_row_order=True` is opted in), detect duplicate timestamps, support expanding & sliding windows, and support group-aware temporal splits.

3. **Caller-Trusted Replication Strings (`src/upi/validation/engine.py#L180-L215`)**
   - *Observed:* A caller supplying `independence_method="external_audit"` or `"verified_split_archive"` bypasses `UNKNOWN` key overlap without any cryptographic dataset manifest signature or trusted issuer key verification.
   - *Target Fix:* Introduce explicit 4-tier provenance & attestation levels (`CALLER_ASSERTED`, `ISSUER_IDENTIFIED`, `CRYPTOGRAPHICALLY_ATTESTED`, `INDEPENDENTLY_AUDITED`) backed by Ed25519 dataset manifest attestations and trusted auditor key verification, plus enriched lifecycle states (`DISCOVERED`, `CANDIDATE`, `EVALUATED`, `REPLICATED`, `VERIFIED`, `CONTEXTUAL`, `DEPRECATED`, `REJECTED`, `CONTRADICTED`, `REVALIDATION_REQUIRED`).

---

## 2. Product Usability, Provenance, Ecosystem & Packaging Gaps

| Domain | Current State (`v0.5.0`) | Target Gap Closure |
|---|---|---|
| **Public Identity** | `UPI` (`upi-engine`) — shadowed by India's UPI payment network | Complete rebrand to **`VeriPattern`** (`veripattern`) + tested legacy `upi` deprecation shim |
| **Beginner UX** | Requires orchestrating 6 engine calls manually (`PatternEngine`, `ingest`, `discover`, `register`, `evaluate`, `evaluate_transfer`) | High-level `veripattern.analyze(...)` API & CLI + plain-language `AnalysisReport` (JSON & self-contained HTML) |
| **Leakage Diagnostics** | Partial guards split across `ingestion` & `validation` | Unified `LeakageAuditor` (`Target`, `Future`, `Overlap`, `Group`, `Duplicate`, `Preprocessing`, `Feature-Selection`, `Oversampling`, `Rolling-Window`, `Forecast-Horizon` checks) |
| **Experiment Registry** | No dedicated experiment/replay store (only pattern definitions/evaluations) | SQLite-backed `ExperimentRegistry` storing code/env/seed provenance, reproducible replay, dataset-to-pattern-to-model lineage, and stale-evidence detection |
| **ML Integrations** | `scikit-learn` transformer + `torch` tensor helper + dict MLflow stub | Tested adapters for `scikit-learn`, `XGBoost`, `LightGBM`, live `PyTorch`, `Polars`, optional `MLflow`/`River`/`Airflow`/`Dagster` wrappers |
| **Benchmarks & Evidence** | Good synthetic/sklearn baselines, but missing gradient-boosted baselines & peak memory comparison across domains | Reproducible multi-domain suite comparing `LogReg/Ridge`, `XGBoost`, `LightGBM`, `MLP`, manual FE, and `VeriPattern` + 4 public-data case studies |
| **Container & Conda** | Root Dockerfile (`pip install -e .`), no healthcheck, no Conda recipe | Hardened non-root `Dockerfile`, `HEALTHCHECK`, updated `docker-compose`, valid `conda/meta.yaml` |
| **Governance & Hub** | Basic `PatternPackManager` reviews (`1-5` stars) with no moderation lifecycle | Explicit Hub state machine (`draft`, `submitted`, `security_scanned`, `verified`, `flagged`, `quarantined`, `deprecated`, `revoked`), `MAINTAINERS.md`, release checklist |
| **Compliance & Academic** | Basic `PRIVACY.md` / `RESEARCH_REFERENCES.md` | Non-certifying structured audit/compliance evidence exporter + `docs/PAPER.md` summarizing architecture & real empirical evaluation |
