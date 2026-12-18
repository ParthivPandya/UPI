# Current State Audit (`VeriPattern v0.9.0`)

**Updated:** 2026-12-18 (`veripattern v0.9.0`)  
**Repository:** `https://github.com/ParthivPandya/VeriPattern`  
**Status:** **Beta** (remains `0.x` until external scientific/security reviews and multiple active maintainers are established for `v1.0.0`)

VeriPattern organizes its offline, no-LLM/no-GPU architecture into three clear products: **VeriPattern Audit** (`veripattern.audit`), **VeriPattern Validate** (`veripattern.analyze`), and **VeriPattern Registry** (`ExperimentRegistry` + portable `veripattern-evidence/`).

---

## Key Verified Capabilities (`v0.9.0`)
1. **VeriPattern Audit (`veripattern.audit` & `LeakageAuditor`, L1–L8):** Sub-second 12-check auditing covering linear & non-linear single-feature proxies (rank ROC-AUC + CV depth-4 trees), full-data target encoding (`target_encoding_leakage`), candidate `groups`/`timestamp` inference, pre-scaled matrix warnings, severe near-duplicate flagging, multi-step `horizon_contamination`, separated covariate `distribution_shift` reporting (`drift_assessment`), and structure-preserving parallel permutations (`n_permutations=19` default, $p_{\min}=0.05$).
2. **VeriPattern Validate (`veripattern.analyze`, `ScientificExecutionAttestation`):** Truthful fold-execution attestation (`NOT_REQUESTED`..`FAILED`), `purge_samples`/`embargo_samples`/`label_end_times` exposed directly in high-level purged CV, dedicated `PanelTimeSeriesSplit` & `sort_timestamps`, `strict_task`, and `NO_COMPATIBLE_PATTERN` handling.
3. **VeriPattern Registry & Trust Tooling:** Append-only immutable `ExperimentRegistry` (`leakage_status="NOT_EVALUATED"` default, `vp_experiment_events`, `create_revision`, full source/git/wheel/lock provenance, `replay` vs `re_evaluate`), fail-closed suppression ISO expiry + governance, pinned-auditor `verify_evidence_bundle(..., require_pinned_auditor=True)`, `.github/actions/veripattern-gate/action.yml`, and the 210-scenario Public Leakage Challenge Suite.
