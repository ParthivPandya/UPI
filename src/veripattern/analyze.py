"""High-level user-friendly VeriPattern API: one-call leakage audit, discovery, replication & transferability report."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from veripattern.core.models import (
    Modality,
    ReplicationEvidence,
    VerificationState,
)
from veripattern.detectors.base import UnsupportedDetectorError
from veripattern.leakage import LeakageAuditor, LeakageAuditReport
from veripattern.registry import ExperimentRecord, ExperimentRegistry
from veripattern.registry.experiments import capture_runtime_environment, compute_code_fingerprint
from veripattern.sdk.engine import PatternEngine
from veripattern.transfer.engine import TransferExperimentReport


class AnalysisReport(BaseModel):
    """Beginner-friendly, decision-ready JSON / HTML / CLI summary of VeriPattern checks."""

    summary: str
    modality: str
    domain: str
    task_type: str
    cv_strategy: str
    sample_count: int
    feature_columns: list[str] = Field(default_factory=list)
    leakage_report: LeakageAuditReport
    discovered_patterns_count: int = 0
    verified_patterns_count: int = 0
    top_patterns: list[dict[str, Any]] = Field(default_factory=list)
    transfer_report: TransferExperimentReport | None = None
    recommendations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    experiment_id: str | None = None

    def to_json(self, output_path: str | Path | None = None) -> str:
        text = self.model_dump_json(indent=2)
        if output_path is not None:
            Path(output_path).write_text(text, encoding="utf-8")
        return text

    def to_html(self, output_path: str | Path | None = None) -> str:
        checks_rows = "\n".join(
            "<tr>"
            f"<td><code>{html.escape(c.check_id)}</code></td>"
            f"<td>{html.escape(c.name)}</td>"
            f"<td><span class='badge {html.escape(c.status)}'>{html.escape(c.status.upper())}</span></td>"
            f"<td>{html.escape(c.plain_language_explanation)}</td>"
            "</tr>"
            for c in self.leakage_report.checks
        )
        pat_rows = "\n".join(
            "<tr>"
            f"<td><code>{html.escape(str(p.get('pattern_id', '')))}</code></td>"
            f"<td>{html.escape(str(p.get('name', '')))}</td>"
            f"<td>{html.escape(str(p.get('pattern_type', '')))}</td>"
            f"<td>{html.escape(str(p.get('verification_state', '')))}</td>"
            "</tr>"
            for p in self.top_patterns
        )
        tr_block = "<p>No supervised transfer evaluation requested.</p>"
        if self.transfer_report is not None:
            t = self.transfer_report
            tr_block = (
                f"<p><strong>Verdict:</strong> <code>{html.escape(t.verdict)}</code> | "
                f"<strong>Metric ({html.escape(t.metric_name)}):</strong> "
                f"{t.baseline_mean:.4f} (baseline) -> {t.pattern_assisted_mean:.4f} (assisted, "
                f"delta={t.performance_delta:+.4f}, p={t.p_value:.4g})</p>"
                f"<p>{html.escape(t.explanation)}</p>"
            )
        recs = "".join(f"<li>{html.escape(r)}</li>" for r in self.recommendations)
        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>VeriPattern Analysis Report</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; line-height: 1.5; }}
  h1, h2 {{ color: #38bdf8; }}
  .card {{ background: #1e293b; border-radius: 8px; padding: 1.2rem; margin-bottom: 1.5rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
  th, td {{ padding: 0.55rem 0.75rem; border-bottom: 1px solid #334155; text-align: left; font-size: 0.9rem; }}
  th {{ background: #020617; color: #94a3b8; }}
  .badge {{ padding: 0.2rem 0.5rem; border-radius: 9999px; font-size: 0.75rem; font-weight: 700; }}
  .pass {{ background: #166534; color: #dcfce7; }}
  .warn {{ background: #854d0e; color: #fef9c3; }}
  .fail {{ background: #991b1b; color: #fee2e2; }}
</style>
</head>
<body>
  <h1>VeriPattern Analysis Report</h1>
  <div class="card">
    <p><strong>Summary:</strong> {html.escape(self.summary)}</p>
    <p><strong>Modality:</strong> {html.escape(self.modality)} | <strong>Task:</strong> {html.escape(self.task_type)} |
       <strong>CV:</strong> {html.escape(self.cv_strategy)} | <strong>Samples:</strong> {self.sample_count} |
       <strong>Experiment ID:</strong> <code>{html.escape(self.experiment_id or 'ephemeral')}</code></p>
  </div>
  <div class="card">
    <h2>1. 10-Point Leakage Audit ({html.escape(self.leakage_report.risk_level.upper())})</h2>
    <table><thead><tr><th>ID</th><th>Check</th><th>Status</th><th>Explanation</th></tr></thead>
    <tbody>{checks_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>2. Discovered &amp; Validated Patterns ({self.discovered_patterns_count} discovered, {self.verified_patterns_count} verified)</h2>
    <table><thead><tr><th>Pattern ID</th><th>Name</th><th>Type</th><th>State</th></tr></thead>
    <tbody>{pat_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>3. Controlled Transferability Evaluation</h2>
    {tr_block}
  </div>
  <div class="card">
    <h2>4. Actionable Recommendations</h2>
    <ul>{recs}</ul>
  </div>
</body>
</html>
"""
        if output_path is not None:
            Path(output_path).write_text(doc, encoding="utf-8")
        return doc


def _load_input_table(source: Any) -> pd.DataFrame | np.ndarray:
    if isinstance(source, (str, Path)):
        p = Path(source)
        suf = p.suffix.lower()
        if suf == ".csv":
            return pd.read_csv(p)
        if suf == ".json":
            return pd.read_json(p)
        if suf == ".parquet":
            return pd.read_parquet(p)
        if suf == ".npy":
            return np.load(p)
        raise ValueError(f"Unsupported file format '{suf}'. Use .csv, .json, .parquet, or .npy.")
    if isinstance(source, (pd.DataFrame, np.ndarray)):
        return source
    if isinstance(source, list):
        return pd.DataFrame(source)
    raise TypeError(f"Unsupported data input type: {type(source).__name__}")


def _resolve_estimator_spec(estimator: Any, is_clf: bool, seed: int) -> Any:
    if estimator is None or not isinstance(estimator, str):
        return estimator
    key = estimator.lower().strip()
    if key in ("xgb", "xgboost"):
        from veripattern.adapters.ml_frameworks import XGBoostPatternAdapter

        return XGBoostPatternAdapter.default_estimator(is_clf=is_clf, random_state=seed)
    if key in ("lgb", "lgbm", "lightgbm"):
        from veripattern.adapters.ml_frameworks import LightGBMPatternAdapter

        return LightGBMPatternAdapter.default_estimator(is_clf=is_clf, random_state=seed)
    if key in ("rf", "random_forest"):
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        return (
            RandomForestClassifier(n_estimators=40, random_state=seed)
            if is_clf
            else RandomForestRegressor(n_estimators=40, random_state=seed)
        )
    if key in ("torch", "pytorch"):
        from veripattern.adapters.ml_frameworks import PyTorchTabularEstimator

        return PyTorchTabularEstimator(is_clf=is_clf, random_state=seed)
    return None


def analyze(
    data: Any,
    *,
    target: str | np.ndarray | list[Any] | None = None,
    task: Literal["auto", "classification", "regression"] = "auto",
    timestamp: str | Any | None = None,
    groups: str | Any | None = None,
    validation: Literal[
        "auto", "stratified", "kfold", "group", "walk_forward", "purged_walk_forward", "sliding_walk_forward"
    ] = "auto",
    forecast_horizon: int | None = None,
    metric: str = "auto",
    domain: str = "general",
    test_data: Any | None = None,
    replication_data: Any | None = None,
    replication_evidence: ReplicationEvidence | None = None,
    estimator: Any = None,
    registry: ExperimentRegistry | None = None,
    registry_db: str | Path | None = None,
    experiment_name: str | None = None,
    parent_experiment_id: str | None = None,
    output_html: str | Path | None = None,
    output_json: str | Path | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> AnalysisReport:
    """
    One-call VeriPattern workflow for tabular & time-series ML:
      1. Runs 10-point leakage audit (target, future, overlap, group, global scaling, windows).
      2. Discovers & validates FDR-controlled patterns without leaking target/future fields.
      3. Evaluates controlled CV baseline vs. pattern-assisted transferability & negative-transfer risk.
      4. Optionally records complete provenance & replay metadata to ExperimentRegistry and writes HTML/JSON.
    """
    loaded = _load_input_table(data)
    df = loaded.copy() if isinstance(loaded, pd.DataFrame) else pd.DataFrame(
        np.asarray(loaded) if np.asarray(loaded).ndim == 2 else np.asarray(loaded).reshape(-1, 1),
        columns=[f"f_{i}" for i in range(np.asarray(loaded).shape[1] if np.asarray(loaded).ndim == 2 else 1)],
    )

    ts_col: str | None = timestamp if isinstance(timestamp, str) and timestamp in df.columns else None
    ts_vec: Any = df[ts_col] if ts_col is not None else timestamp

    grp_col: str | None = groups if isinstance(groups, str) and groups in df.columns else None
    grp_vec: np.ndarray | None = (
        df[grp_col].to_numpy()
        if grp_col is not None
        else (np.asarray(groups) if groups is not None else None)
    )

    tgt_col: str | None = None
    y_vec: np.ndarray | None = None
    if isinstance(target, str):
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in data columns {list(df.columns)}.")
        tgt_col = target
        y_vec = df[target].to_numpy()
    elif target is not None:
        y_vec = np.asarray(target)

    # Feature columns exclude target, timestamp, and group identifier cleanly
    excluded = {c for c in (tgt_col, ts_col, grp_col) if c is not None}
    feat_df = df.drop(columns=[c for c in excluded if c in df.columns])
    num_feat_df = feat_df.select_dtypes(include=[np.number])

    is_ts = ts_vec is not None or validation in ("walk_forward", "purged_walk_forward", "sliding_walk_forward")
    modality = Modality.TIME_SERIES if is_ts else Modality.TABULAR

    # 1. Determine CV strategy cleanly
    eff_cv = validation
    if eff_cv == "auto":
        if is_ts:
            eff_cv = "walk_forward"
        elif grp_vec is not None:
            eff_cv = "group"

    # 2. Run 10-point leakage audit BEFORE fitting anything
    audit_df = feat_df.copy()
    preprocs = [estimator] if estimator is not None and not isinstance(estimator, str) and hasattr(estimator, "mean_") else None
    leakage_rep = LeakageAuditor().audit(
        audit_df,
        y_vec,
        X_test=_load_input_table(test_data) if test_data is not None else None,
        timestamps=ts_vec,
        groups=grp_vec,
        cv_strategy=eff_cv,
        forecast_horizon=forecast_horizon,
        preprocessors=preprocs,
    )

    # 3. Infer task cleanly when task="auto"
    if task == "auto":
        if y_vec is None:
            eff_task = "unsupervised"
            is_clf = False
        else:
            uniq = np.unique(y_vec)
            is_clf = (
                y_vec.dtype.kind in ("U", "S", "O", "b")
                or (len(uniq) <= 10 and np.all(np.equal(np.mod(np.asarray(uniq, dtype=float), 1), 0)))
            )
            eff_task = "classification" if is_clf else "regression"
    else:
        eff_task = task
        is_clf = eff_task == "classification"

    # 4. Ingest safely (target isolated, evaluation_mode=True) and discover patterns
    eng = PatternEngine(":memory:")
    ds_train = eng.ingest(
        df,
        modality=modality,
        domain=domain,
        dataset_id=f"analyze-{domain}",
        timestamp_column=ts_col,
        target_column=tgt_col,
        exclude_columns=[grp_col] if grp_col else None,
        forecast_horizon=max(0, int(forecast_horizon or 0)),
        evaluation_mode=True,
    )
    cands = eng.discover(ds_train, algorithms=["temporal" if modality == Modality.TIME_SERIES else "statistical"])
    for c in cands:
        eng.register(c)

    # 5. Optional independent replication evaluation
    if replication_data is not None and cands:
        rep_loaded = _load_input_table(replication_data)
        ds_rep = eng.ingest(
            rep_loaded,
            modality=modality,
            domain=domain,
            dataset_id=f"analyze-{domain}-rep",
            source_id=replication_evidence.source_id if replication_evidence else "replication_source",
            timestamp_column=ts_col,
            target_column=tgt_col,
            exclude_columns=[grp_col] if grp_col else None,
            evaluation_mode=True,
        )
        rep_ev = replication_evidence or ReplicationEvidence(
            dataset_id=ds_rep.dataset_id,
            dataset_hash=ds_rep.dataset_hash,
            source_id="replication_source",
            cohort_id="replication_cohort",
            independence_method="verified_cohort",
            is_independent_replication=True,
        )
        for c in cands[:3]:
            eng.evaluate(c, dataset=ds_rep, replication=rep_ev, seed=seed)

    # 6. Controlled CV transfer evaluation when supervised target is available and at least one compatible pattern exists
    transfer_rep: TransferExperimentReport | None = None
    warnings_list: list[str] = list(ds_train.quality.warnings)
    resolved_est = _resolve_estimator_spec(estimator, is_clf=is_clf, seed=seed)

    if y_vec is not None and not num_feat_df.empty and len(num_feat_df) >= 10:
        X_mat = num_feat_df.to_numpy(dtype=float)
        compatible_cand = None
        schema_probe = {
            "modality": modality.value,
            "domain": domain,
            "columns": list(num_feat_df.columns),
            "sample_count": len(num_feat_df),
        }
        for c in cands:
            try:
                det = eng.detectors.resolve(c.pattern)
                ok, _ = det.is_compatible(c.pattern, schema_probe)
                if ok:
                    compatible_cand = c
                    break
            except UnsupportedDetectorError as exc:
                warnings_list.append(str(exc))

        if compatible_cand is not None:
            # Handle forecast_horizon shift identically to ds_train if requested on df directly
            y_eval = y_vec
            ts_eval = ts_vec
            grp_eval = grp_vec
            if forecast_horizon and forecast_horizon > 0 and len(X_mat) > forecast_horizon:
                h = int(forecast_horizon)
                X_mat = X_mat[:-h]
                y_eval = y_vec[h:]
                if ts_eval is not None:
                    ts_eval = pd.Series(ts_eval).iloc[:-h].reset_index(drop=True)
                if grp_eval is not None:
                    grp_eval = grp_eval[:-h]

            try:
                transfer_rep = eng.evaluate_transfer(
                    compatible_cand.pattern.pattern_id,
                    X_mat,
                    y_eval,
                    target_domain=domain,
                    task_type=eff_task if eff_task in ("classification", "regression") else "auto",
                    cv_strategy=eff_cv,
                    eval_metric=metric,
                    groups=grp_eval,
                    timestamps=ts_eval,
                    estimator=resolved_est,
                    n_splits=min(n_splits, max(2, len(X_mat) // 4)),
                    seed=seed,
                )
            except ValueError as exc:
                warnings_list.append(f"Transfer evaluation skipped: {exc}")

    top_patterns = [
        {
            "pattern_id": c.pattern.pattern_id,
            "name": c.pattern.name,
            "pattern_family": c.pattern.pattern_family.value,
            "pattern_type": c.pattern.pattern_type,
            "verification_state": c.pattern.lifecycle.verification_state.value,
        }
        for c in cands[:5]
    ]
    verified_ids = [
        c.pattern.pattern_id
        for c in cands
        if c.pattern.lifecycle.verification_state == VerificationState.VERIFIED
    ]

    recs: list[str] = []
    if not leakage_rep.passed:
        recs.append("CRITICAL: Resolve failed leakage checks before trusting any downstream validation score.")
    if not verified_ids and cands:
        recs.append("Supply an independent replication dataset (e.g. `replication_data=...` + `ReplicationEvidence`) to promote provisional patterns to VERIFIED.")
    if transfer_rep is not None and transfer_rep.negative_transfer_detected:
        recs.append("Negative transfer detected: do NOT deploy discovered pattern features on this target task.")
    elif transfer_rep is not None and transfer_rep.verdict == "positive_transfer":
        recs.append("Validated positive transfer established cleanly inside leakage-isolated CV folds.")
    if not recs:
        recs.append("Audit passed cleanly; export validated artifacts via PatternPack or log additional independent cohorts.")

    summary = (
        f"{leakage_rep.summary} Discovered {len(cands)} pattern(s) ({len(verified_ids)} verified)."
        + (f" Transfer verdict: {transfer_rep.verdict} ({transfer_rep.metric_name} delta={transfer_rep.performance_delta:+.4f})." if transfer_rep else "")
    )

    exp_id: str | None = None
    reg_instance = registry or (ExperimentRegistry(registry_db) if registry_db is not None else None)
    if reg_instance is not None or experiment_name is not None:
        if reg_instance is None:
            reg_instance = ExperimentRegistry(":memory:")
        metrics_map: dict[str, float] = {}
        if transfer_rep is not None:
            metrics_map = {
                "baseline_mean": transfer_rep.baseline_mean,
                "assisted_mean": transfer_rep.pattern_assisted_mean,
                "delta": transfer_rep.performance_delta,
                "p_value": transfer_rep.p_value,
            }
        rec = ExperimentRecord(
            name=experiment_name or f"analyze-{domain}",
            dataset_id=ds_train.dataset_id,
            dataset_hash=ds_train.dataset_hash,
            domain=domain,
            modality=modality.value,
            task_type=eff_task,
            target_column=tgt_col,
            timestamp_column=ts_col,
            cv_strategy=eff_cv,
            metric_name=transfer_rep.metric_name if transfer_rep else metric,
            seed=seed,
            discovered_pattern_ids=[c.pattern.pattern_id for c in cands],
            verified_pattern_ids=verified_ids,
            model_artifact_ref=transfer_rep.estimator_used if transfer_rep else None,
            leakage_passed=leakage_rep.passed,
            transfer_verdict=transfer_rep.verdict if transfer_rep else None,
            metrics=metrics_map,
            parent_experiment_id=parent_experiment_id,
            package_versions=capture_runtime_environment(),
            code_sha256=compute_code_fingerprint(),
            config_payload=json.loads(
                json.dumps(
                    {
                        "target": tgt_col,
                        "task": task,
                        "timestamp": ts_col,
                        "validation": validation,
                        "forecast_horizon": forecast_horizon,
                        "metric": metric,
                        "n_splits": n_splits,
                    }
                )
            ),
        )
        exp_id = reg_instance.log_experiment(rec)

    report = AnalysisReport(
        summary=summary,
        modality=modality.value,
        domain=domain,
        task_type=eff_task,
        cv_strategy=eff_cv,
        sample_count=len(df),
        feature_columns=list(num_feat_df.columns),
        leakage_report=leakage_rep,
        discovered_patterns_count=len(cands),
        verified_patterns_count=len(verified_ids),
        top_patterns=top_patterns,
        transfer_report=transfer_rep,
        recommendations=recs,
        warnings=warnings_list,
        experiment_id=exp_id,
    )
    if output_html is not None:
        report.to_html(output_html)
    if output_json is not None:
        report.to_json(output_json)
    return report
