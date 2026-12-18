# Current State Audit (`VeriPattern v0.8.0`)

**Updated:** 2026-12-18 (`veripattern v0.8.0`)  
**Repository:** `https://github.com/ParthivPandya/VeriPattern`  
**Status:** **Beta** (remains `0.x` until external scientific/security reviews and multiple active maintainers are established for `v1.0.0`)

VeriPattern focuses on leakage-free ML auditing, empirical `sklearn.Pipeline` permutation checks, overlapping-label purged validation, and provenance tracking—without requiring LLMs, GPUs, or cloud vector databases.

---

## Key Verified Capabilities (`v0.8.0`)
1. **Lean Standalone Audit Engine (`veripattern.audit` & `LeakageAuditor`, L1–L8):** Sub-second 12-check auditing covering linear & non-linear single-feature proxies (ROC-AUC, CV depth-2 trees), full-data target encoding (`target_encoding_leakage`), candidate `groups`/`timestamp` inference, pre-scaled matrix warnings, near-duplicate cross-split detection, and adversarial covariate drift (`adversarial_drift`).
2. **Pipeline Inspection & Leakly-Style Permutation Backstop:** `veripattern.audit(pipeline, X, y, cv=..., run_permutation_test=True, n_jobs=-1)` audits nested sklearn `Pipeline`/`ColumnTransformer` steps, measures pre-fit optimism gaps, and compares real CV vs shuffled-label baselines.
3. **Holdout Reuse Guard, Non-Tabular Splits & CI Ecosystem:** `ExperimentRegistry` `holdout_reuse_leakage` counter, `audit_text_splits` / `audit_image_splits`, PyTorch Lightning & HF Trainer callbacks, SARIF v2.1.0, `veripattern.toml` config + suppressions, `pytest11` plugin, `.pre-commit-hooks.yaml`, Model Info Sheet export, Jupyter `_repr_html_()`, and Polars conversion.
4. **Opt-In Fold-Local Discovery & Offline Validation Suite:** `veripattern.analyze(..., discover=False|True)`, `PurgedEmbargoedSplit`, `PlaceboValidator`, `evaluate_cross_index_transfer`, `validate_series`, portable 14-file `veripattern-evidence/` bundles, Ed25519 external auditor roots, and SQLite/DuckDB/Postgres+pgvector/S3 storage.
