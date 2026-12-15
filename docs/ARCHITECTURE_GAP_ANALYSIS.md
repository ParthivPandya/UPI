# Architecture Gap Analysis (`v0.5.0` → `v0.7.0`)

**Updated:** 2026-12-15 (`veripattern v0.7.0`)  
**Repository:** `https://github.com/ParthivPandya/VeriPattern`

This document records the concrete scientific, architectural, packaging, and governance gaps identified across prior audits and their resolution state in **`VeriPattern v0.7.0`**.

---

## 1. Closed `v0.5.0` & `v0.6.0` P0 Scientific Integrity Gaps

1. **Nested Fold-Local Discovery (`src/veripattern/transfer/engine.py`, `src/veripattern/analyze.py`) — Closed in `v0.7.0`**
   - *Prior Issue (`v0.6.0`):* `analyze()` discovered patterns on the full input dataset before cross-validation.
   - *Resolution:* Added `TransferabilityEngine.evaluate_nested_transfer(...)` running ingestion, pattern discovery, pattern selection, categorical encoding, and imputation strictly inside each outer training fold, regression-tested with future-only holdout patterns.
2. **4-State Auditor Status Semantics (`src/veripattern/leakage/auditor.py`) — Closed in `v0.7.0`**
   - *Prior Issue (`v0.6.0`):* Omitting `X_test`, `groups`, `timestamps`, or `preprocessors` defaulted checks to `"pass"` / green `"PASSED"`.
   - *Resolution:* Added explicit `"not_evaluated"`, `checks_evaluated`, `checks_not_evaluated`, `evidence_coverage_pct`, `missing_inputs`, recursive `Pipeline`/`ColumnTransformer` inspection, standardized SMOTE neighbor distance checks, and `overall_assessment: NO_KNOWN_ISSUES | ISSUES_FOUND | INSUFFICIENT_EVIDENCE`.
3. **Genuine Untouched `test_data` Evaluation & 4-Role Contract (`src/veripattern/analyze.py`) — Closed in `v0.7.0`**
   - *Prior Issue (`v0.6.0`):* `test_data` was audited only for overlap in `analyze()`.
   - *Resolution:* Explicitly separated `validation_data`, `replication_data`, `test_data` (`HoldoutEvaluationReport` with CIs, permutation p-values, and `EvaluationRecord`), and `reference_data`.
4. **Group-Wise Horizon Alignment (`src/veripattern/ingestion/engine.py`) — Closed in `v0.7.0`**
   - *Prior Issue (`v0.6.0`):* Global array slicing `X[:-h], y[h:]` risked cross-group label bleeding on panel time-series.
   - *Resolution:* Added `align_forecast_horizon(...)` isolating each entity group cleanly with both `horizon_unit="rows"` and elapsed `horizon_unit="timedelta"` + irregular cadence warnings.
5. **External Auditor Trust Root (`src/veripattern/packs/manager.py`, `src/veripattern/validation/engine.py`) — Closed in `v0.7.0`**
   - *Prior Issue (`v0.6.0`):* Self-generated keys registered via `register_publisher` could qualify as `INDEPENDENTLY_AUDITED`.
   - *Resolution:* `sign_replication_manifest()` never self-grants `INDEPENDENTLY_AUDITED`; `TrustedKeyStore.register_auditor(...)` enforces explicit `key_role="independent_auditor"`, key expiry, revocation, audit history, and binds `audit_report_hash`, `methodology`, `split_protocol`, and `reviewer_identity`.
6. **Stricter Temporal Auto-CV & Mixed Categoricals (`src/veripattern/transfer/engine.py`, `src/veripattern/adapters/integrations.py`) — Closed in `v0.7.0`**
   - *Resolution:* `cv_strategy="auto"` selects `"walk_forward"` whenever `timestamps` are present, tracks skipped/used folds, and adds fold-isolated OneHot/Ordinal encoding with unseen/missing category handling + explicit excluded-column reporting.
7. **Inside-Fold Preprocessor Parity, Chronological Checks, Lean Core & Cross-OS CI — Closed in `v0.6.0–v0.7.0`**
   - *Resolution:* Fold-fitted median imputation parity, CRLF-normalized `compute_key_id`, modular extras (`[cli]`, `[api]`, ..., `[all]`), MkDocs Material site, and Ubuntu/Windows/macOS CI.

---

## 2. Implemented P1 Trust, Firewall, Falsification & Benchmark Modules (`v0.7.0`)

- **Portable Evidence Bundles (`src/veripattern/evidence/`):** 14-file `veripattern-evidence/` directory + SHA-256 checksums + optional Ed25519 signature + `veripattern evidence verify`.
- **ML Validation Firewall, Evidence Cards & CI Gate (`src/veripattern/firewall/`, `.github/actions/veripattern-gate`):** `validate_pipeline()`, `generate_evidence_cards()`, and `veripattern gate`.
- **Counterexample & Falsification Engine (`src/veripattern/falsification/`):** Regime-slice, group, missingness, and feature-shift probing.
- **Replication Programme (`src/veripattern/validation/programme.py`, `docs/TRUST_AND_EVIDENCE.md`):** Preserves failed/contradicting replications alongside public Trust Center & Security CI (`CodeQL`, `pip-audit`, CycloneDX SBOM, Dependabot).

---

## 3. Remaining Open Roadmap Toward `v0.8–v1.0`

1. **Full External Benchmark Suites (`v0.8`):** Automated OpenML-CC18 / UCR-UEA / M4-M5 multi-dataset harness and head-to-head external AutoGluon/FLAML/tsfresh runs archived at scale.
2. **Distributed / Multi-Million Row Out-of-Core Stress Suites (`v0.9`):** Default CI currently exercises up to `100,000` streaming rows (with `1M` available via `--include-1m`).
3. **Human Governance & Third-Party Audits (`v1.0` Gate):** Additional independent active maintainers, external human ML scientific review, and external third-party security audit before leaving Beta (`0.x`).
4. **Future Ecosystem:** Hosted public Pattern Hub web portal, `.NET` / `Java` / `Rust` SDKs, and neural multimodal encoders.
