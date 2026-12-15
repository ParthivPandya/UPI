# API Reference (`VeriPattern v0.7.0`)

## 1. High-Level Developer API (Recommended Entry Point)
```python
import veripattern

report = veripattern.analyze(
    data=df,
    target="label",
    task="classification",         # "auto" | "classification" | "regression"
    timestamp="timestamp",         # optional chronological column
    validation="walk_forward",     # "auto" | "stratified" | "kfold" | "group" | "walk_forward" | "purged_walk_forward" | "sliding_walk_forward"
    forecast_horizon=1,
    replication_data=df_val,       # optional independent replication cohort
    estimator="xgboost",           # sklearn estimator or "xgboost" | "lightgbm" | "pytorch" | "rf"
    registry_db="experiments.db",  # optional ExperimentRegistry SQLite provenance
    output_html="report.html",
)
```

## 2. Core & Provenance Python SDK (`veripattern`)
- `veripattern.PatternEngine`: full lower-level engine orchestration (`ingest`, `discover`, `evaluate`, `register`, `search`, `audit_leakage`, `check_applicability`, `analyze_contradiction`, `compose`, `evaluate_transfer`, `evaluate_transfer_batch`, `explain`, `export_pack`, `install_pack`, `build_execution_contract`).
- `veripattern.audit_leakage(...)` / `veripattern.LeakageAuditor`: 10-check leakage diagnostics (`target_leakage`, `future_leakage`, `train_test_overlap`, `group_overlap`, `duplicate_rows`, `global_preprocessing_leakage`, `feature_selection_leakage`, `oversampling_leakage`, `rolling_window_leakage`, `horizon_contamination`).
- `veripattern.ExperimentRegistry`: SQLite-backed provenance, environment capture, dataset-to-pattern-to-model lineage, stale-evidence detection (`detect_stale_evidence`), and deterministic `replay`.
- `veripattern.sign_replication_manifest` / `veripattern.verify_replication_manifest`: Ed25519 dataset manifest attestations for `CRYPTOGRAPHICALLY_ATTESTED` & `INDEPENDENTLY_AUDITED` tiers.
- `veripattern.adapters`: `XGBoostPatternAdapter`, `LightGBMPatternAdapter`, `PyTorchTabularClassifier`/`Regressor`, `VeriPatternTabularPreprocessor` (mixed numeric + OneHot/Ordinal categoricals), `VeriPatternPatternFeatureTransformer`, `dataframe_to_pandas`, `run_pipeline_validation_step`.
- **Lightweight Offline Quantitative & Time-Series Validation (`numpy`/`pandas` zero-network):**
  - `veripattern.PurgedEmbargoedSplit`: overlapping label (`label_end_times`) purging & `embargo_pct` walk-forward CV.
  - `veripattern.PlaceboValidator`: shuffled labels, time-shifted labels, and random-entry noise baselines.
  - `veripattern.evaluate_cross_index_transfer`: train on one index/market (`SP500`), evaluate out-of-sample across N-1 held-out indices (`NASDAQ`, `DAX`, `NIFTY50`, `NIKKEI`).
  - `veripattern.deflated_performance_probability`, `veripattern.white_reality_check`, `veripattern.holm_bonferroni_adjust`: overfitting & multiple-testing correction.
  - `veripattern.validate_series`: unified offline validator emitting machine-readable JSON `RobustnessVerdictReport` (`PASS | WARN | FAIL`).
- **Evidence, Firewall, Falsification & Governance:** `export_evidence_bundle`, `verify_evidence_bundle`, `ValidationFirewall` (`validate_pipeline`, `generate_evidence_cards`), `FalsificationEngine`, `ReplicationProgrammeRegistry`.
- `veripattern.packs.PatternHubCatalog`: moderation workflow (`submit`, `scan_and_verify`, `approve_verified`, `flag_pack`, `quarantine_pack`, `deprecate_pack`, `revoke_pack`).
- `veripattern.privacy.export_compliance_evidence_bundle`: non-certifying audit evidence package exporter.
- `import upi`: deprecated compatibility shim forwarding to `veripattern` with `DeprecationWarning`.

## 3. REST API (FastAPI + OpenAPI)
Run `veripattern serve --port 8000` and inspect `/docs`:
- `GET /health`, `GET /schema/envelope`, `POST /discover`, `POST /v1/patterns/{id}/evaluations`, `POST /v1/patterns/{id}/replications`, `POST /v1/patterns/{id}/applicability`, `GET /v1/patterns/{id}/evidence`, `GET /v1/patterns/{id}/scorecard`, `POST /search`, `POST /occurrences/scan`, `POST /contradictions`, `POST /compose`, `GET /patterns/{id}/explain`, `GET /patterns/{id}/jsonld`, `GET /patterns/{id}/provo`, `GET /patterns/{id}/turtle`, `GET /patterns/{id}/shacl`, `GET /packs`, `GET /packs/{pack_id}/{version}`, `POST /packs`.

## 4. CLI (`veripattern`, deprecated alias `upi`)
- `veripattern analyze` (`--target`, `--timestamp`, `--test-data`, `--validation`, `--horizon`, `--evidence-dir`, `--cards-json`, `--html`, `--json`, `--registry-db`)
- `veripattern validate-suite` (`--target`, `--timestamp`, `--label-end-col`, `--n-trials`, `--n-placebo`, `--json`)
- `veripattern gate` (`--target`, `--test-data`, `--timestamp`, `--groups`, `--validation`, `--require-complete`)
- `veripattern evidence verify` (`<bundle_dir>`, `--public-key`)
- `veripattern discover`, `search`, `inspect`, `validate`, `applicability`, `compare`, `export`, `install`, `publish`, `uninstall`, `update`, `ui`, `benchmark`, `serve`, `mcp`.

## 5. TypeScript SDK (`@veripattern/sdk`)
- `VeriPatternClient` / `VeriPatternError` (`sdk/typescript/veripattern-client.ts`) with legacy `UPIClient` compatibility export (`sdk/typescript/upi-client.ts`).
