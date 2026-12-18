# Architecture Gap Analysis (`v0.5.0` → `v0.9.0`)

**Updated:** 2026-12-18 (`veripattern v0.9.0`)  
**Repository:** `https://github.com/ParthivPandya/VeriPattern`

This document records the concrete scientific, architectural, UX, and ecosystem gaps identified across audits and how they were resolved through **`VeriPattern v0.9.0`**.

---

## 0. Closed `v0.9.0` Evidence Correctness, Purging, Permutation & Registry Gaps

1. **P0.1 Scientific Execution Attestation (`src/veripattern/analyze.py`, `src/veripattern/transfer/engine.py`) — Closed in `v0.9.0`**
   - *Prior Issue (`v0.8.0`):* `AnalysisReport.fold_local_discovery_enforced` defaulted to `True` even when `discover=False`, skipped (`< 10` rows), or failed inside nested CV.
   - *Resolution:* Added explicit `NestedExecutionStatus` (`NOT_REQUESTED | NOT_STARTED | SUCCEEDED | PARTIALLY_SUCCEEDED | SKIPPED | FAILED`) and `ScientificExecutionAttestation` tracking outer folds attempted/succeeded/skipped/failed, per-fold pattern IDs, incomplete reasons, and `attestation_digest`; `fold_local_discovery_enforced` is `True` only when `SUCCEEDED`.
2. **P0.2 Purged Walk-Forward & Panel Time-Series Validation (`src/veripattern/analyze.py`, `transfer/engine.py`) — Closed in `v0.9.0`**
   - *Resolution:* Exposed `purge_samples`, `embargo_samples`, `label_end_times`, `sort_timestamps`, `strict_task`, `validation="purged_walk_forward"`, and `"panel_walk_forward"` (`PanelTimeSeriesSplit`) directly in `analyze()`, with auto-derived horizon purge rationale and strict invalid-combination checks.
3. **P0.3 Structure-Preserving Permutations & Statistical Resolution (`src/veripattern/audit/runner.py`) — Closed in `v0.9.0`**
   - *Resolution:* Default `n_permutations=19` ($p_{\min} = 0.05$) with `profile="permutation" | "strict"`, `unrestricted`, `within_group`, `cluster_shuffle`, `circular_shift`, `block_permutation`, and `panel_block_permutation` nulls, adaptive early stopping, and zero chance-value substitution when permutation fits fail.
4. **P0.4 & P0.5 Append-Only Registry, Manifest Provenance & Replay Separation (`src/veripattern/registry/experiments.py`) — Closed in `v0.9.0`**
   - *Resolution:* Defaulted `leakage_status="NOT_EVALUATED"` and `leakage_passed=None`; replaced `INSERT OR REPLACE` with strict `INSERT`-only immutability, `vp_experiment_events`, `create_revision(...)`, full code/git/tree/wheel/lock provenance, and separate `replay(..., strict_data_match=True)` vs `re_evaluate(...)` contracts.
5. **Section 3 & 4 Gaps — Closed in `v0.9.0`**
   - *Resolution:* Separated covariate `distribution_shift` (`drift_assessment`) from leakage contamination failures; enforced fail-closed suppression ISO expiry validation + governance metadata (`owner`, `issue_ref`, `approved_by`); added `NO_COMPATIBLE_PATTERN` verdict without zero-dummy columns; marked non-decoded image files `NOT_EVALUATED` when Pillow is absent plus inspected/uninspected counts; built the 210-scenario `run_leakage_challenge_suite`; and shipped `.github/actions/veripattern-gate/action.yml`.

---

## 1. Closed `v0.8.0` Hands-On Audit & Usability Gaps

1. **Non-Linear Single-Feature Proxy Leaks (`src/veripattern/leakage/auditor.py`) — Closed in `v0.8.0`**
   - *Prior Issue (`v0.7.0`):* Relying purely on Pearson correlation thresholds (`0.96`/`0.995`) missed `failure = (signal > 0.5)` (`stump AUC = 1.0`, `|r| ~ 0.77`) and zero-correlation symmetric proxies (`u**2 < 1.2`).
   - *Resolution:* Added single-feature rank ROC-AUC, CV depth-2 tree checks, Spearman/tree R², and OOF categorical accuracy, calibrated against real `breast_cancer` (`0.9755` AUC -> `warn`), `wine`, `diabetes`, and `digits` with zero false failures, while transparently documenting pure XOR multi-feature interactions as a known miss. Also replaced the leaky `README.md` and `docs/index.md` `signal > 0.5` quickstarts.
2. **Full-Data Target Encoding, Near-Duplicates, Candidate Inference & Pre-Scaled Arrays — Closed in `v0.8.0`**
   - *Resolution:* Added `target_encoding_leakage` (`L5`, catching deterministic group-to-target rate transforms even after dropping the category column), `train_test_overlap` RMS standardized near-duplicate checks (`< 2.5e-2`), candidate `groups`/`timestamp` inference (flagging inferred ID overlap even when `groups=` is omitted), and pre-scaled input heuristics when no scaler object was passed.
3. **Lean `veripattern.audit` Package, Pipeline Permutation Backstop & Speed — Closed in `v0.8.0`**
   - *Resolution:* Split standalone `veripattern.audit` from heavy Pattern DNA/Hub/MCP modules via lazy PEP 562 `__getattr__` + callable modules; added `veripattern.audit(pipeline, X, y, cv=..., run_permutation_test=True, n_jobs=-1)` detecting pre-fit optimism gaps & shuffled-label leakage; vectorized `StatisticalDiscoveryAlgorithm` and added `discover=False` / `--audit-only`; added `adversarial_drift` covariate shift check and `ExperimentRegistry` `holdout_reuse_leakage` counter.
4. **Developer Workflow Ecosystem & Modality Splits — Closed in `v0.8.0`**
   - *Resolution:* Added canonical L1–L8 taxonomy mapping, `export_model_info_sheet`, SARIF v2.1.0 (`veripattern audit` & `veripattern gate --format sarif`), `veripattern.toml` config with audited suppressions, `pytest11` plugin, `.pre-commit-hooks.yaml`, `audit_text_splits` / `audit_image_splits`, `PyTorchLightningLeakageCallback`, `HFTrainerLeakageCallback`, MLflow/W&B audit helpers, Jupyter `_repr_html_()`, and Polars conversion.

---

## 2. Previously Closed `v0.6.0–v0.7.0` Integrity Gaps (Retained)

- Nested fold-local discovery inside outer CV folds (`evaluate_nested_transfer`), 4-state `not_evaluated` semantics, 4-role `test_data` evaluation, `align_forecast_horizon`, `PurgedEmbargoedSplit`, `PlaceboValidator`, `evaluate_cross_index_transfer`, external `TrustedKeyStore.register_auditor`, mixed categoricals, portable `veripattern-evidence/` bundles, `ValidationFirewall`, `FalsificationEngine`, and CodeQL + `pip-audit` + CycloneDX SBOM CI.

---

## 3. Remaining Open Roadmap Toward `v0.9–v1.0`

1. **Human Governance & External Independent Reviews (`v1.0` Gate):** Additional active maintainers, independent external ML research validation, and external third-party security audit before promoting from Beta (`0.x`) to `1.0.0`.
2. **Full Multi-Million Row Out-of-Core Suites (`v0.9`):** Default CI covers up to `100k` rows (`1M` via `--include-1m`).
3. **Large-Scale External Corpus Automation:** Automated full 72-dataset OpenML-CC18 / AutoML comparison archive at scale beyond local CI runners (currently probed on bundled UCI datasets + optional `--openml` IDs `31`/`37`).
