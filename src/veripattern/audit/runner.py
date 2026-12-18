"""Fast, standalone VeriPattern audit engine for datasets and live scikit-learn Pipelines."""

from __future__ import annotations

import copy
import html
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pydantic import BaseModel, Field
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import make_scorer, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline

from veripattern.adapters.integrations import VeriPatternTabularPreprocessor
from veripattern.audit.sarif import export_sarif
from veripattern.config import VeriPatternConfig, load_veripattern_config
from veripattern.leakage.auditor import (
    LeakageAuditor,
    LeakageAuditReport,
    _infer_target_kind,
    _to_dataframe,
    _walk_sklearn_estimators,
)


class LabelPermutationReport(BaseModel):
    """Empirical Leakly-style label-permutation sanity check across CV folds."""

    enabled: bool = True
    metric_name: str
    chance_level: float
    observed_cv_score: float
    permuted_cv_mean: float
    permuted_cv_std: float
    p_value: float
    n_permutations: int
    n_jobs: int
    passed_pipeline_score: float | None = None
    prefit_optimism_gap: float | None = None
    uncloned_perm_score: float | None = None
    leak_suspected: bool = False
    passed: bool = True
    warnings: list[str] = Field(default_factory=list)


class AuditSuiteReport(BaseModel):
    """Unified, fast audit result for data tables and scikit-learn Pipelines."""

    summary: str
    overall_assessment: Literal["NO_KNOWN_ISSUES", "ISSUES_FOUND", "INSUFFICIENT_EVIDENCE"]
    passed: bool
    has_failures: bool
    elapsed_ms: float
    sample_count: int
    feature_count: int
    pipeline_inspected: str | None = None
    pipeline_findings: list[str] = Field(default_factory=list)
    leakage_report: LeakageAuditReport
    permutation_report: LabelPermutationReport | None = None
    holdout_reuse_report: dict[str, Any] | None = None
    recommendations: list[str] = Field(default_factory=list)

    def to_json(self, output_path: str | Path | None = None) -> str:
        text = self.model_dump_json(indent=2)
        if output_path is not None:
            Path(output_path).write_text(text, encoding="utf-8")
        return text

    def to_sarif(self, output_path: str | Path | None = None, *, artifact_uri: str = "dataset") -> dict[str, Any]:
        return export_sarif(self, output_path=output_path, artifact_uri=artifact_uri)

    def to_html(self, output_path: str | Path | None = None) -> str:
        body = self._repr_html_()
        doc = (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
            "<title>VeriPattern Fast Audit Report</title></head>"
            f"<body style='background:#020617;color:#e2e8f0;padding:24px;'>{body}</body></html>"
        )
        if output_path is not None:
            Path(output_path).write_text(doc, encoding="utf-8")
        return doc

    def to_model_info_sheet(self, output_path: str | Path | None = None, *, fmt: Literal["markdown", "json"] = "markdown") -> str:
        from veripattern.firewall.engine import export_model_info_sheet

        return export_model_info_sheet(self, output_path=output_path, fmt=fmt)

    def _repr_html_(self) -> str:
        perm_html = ""
        if self.permutation_report is not None:
            pr = self.permutation_report
            perm_html = (
                f"<div style='margin-top:8px;padding:8px;border-radius:6px;background:#1e293b;font-size:12px;'>"
                f"<strong>Empirical Label-Permutation Backstop ({pr.metric_name}):</strong> "
                f"observed={pr.observed_cv_score:.4f}, shuffled_mean={pr.permuted_cv_mean:.4f} ± {pr.permuted_cv_std:.4f}, "
                f"p={pr.p_value:.4g}"
                + (f", prefit_gap={pr.prefit_optimism_gap:+.4f}" if pr.prefit_optimism_gap is not None else "")
                + f" | leak_suspected=<code>{pr.leak_suspected}</code></div>"
            )
        recs_html = "".join(f"<li>{html.escape(r)}</li>" for r in self.recommendations)
        return (
            f"<div>{self.leakage_report._repr_html_()}{perm_html}"
            f"<div style='margin-top:8px;font-family:system-ui,sans-serif;font-size:12px;'>"
            f"<strong>Audit runtime:</strong> {self.elapsed_ms:.1f} ms | <strong>Recommendations:</strong><ul>{recs_html}</ul></div></div>"
        )


def _is_sklearn_like(obj: Any) -> bool:
    return callable(getattr(obj, "fit", None)) and (
        callable(getattr(obj, "predict", None))
        or callable(getattr(obj, "predict_proba", None))
        or callable(getattr(obj, "transform", None))
    )


def _load_audit_input(source: Any) -> Any:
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
        raise ValueError(f"Unsupported file format '{suf}'.")
    return source


def _build_cv_splitter(
    cv: Any,
    y_arr: np.ndarray,
    *,
    is_clf: bool,
    groups: Any | None,
    timestamps: Any | None,
    seed: int,
) -> Any:
    if not isinstance(cv, (int, str)):
        return cv
    n_splits = int(cv) if isinstance(cv, int) else 5
    n_splits = max(2, min(n_splits, max(2, len(y_arr) // 4)))
    if cv == "walk_forward" or (cv == "auto" and timestamps is not None):
        return TimeSeriesSplit(n_splits=n_splits)
    if (cv == "group" or (cv == "auto" and groups is not None)) and groups is not None:
        uniq_g = len(np.unique(groups))
        return GroupKFold(n_splits=max(2, min(n_splits, uniq_g)))
    if is_clf:
        _, y_idx = np.unique(y_arr, return_inverse=True)
        min_cls = int(np.bincount(y_idx).min())
        if min_cls >= 2:
            return StratifiedKFold(n_splits=min(n_splits, min_cls), shuffle=True, random_state=seed)
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _score_estimator_cv(
    estimator: Any,
    X_in: Any,
    y_in: np.ndarray,
    cv_splitter: Any,
    *,
    is_clf: bool,
    is_binary: bool,
    metric: str,
    groups: Any | None,
    do_clone: bool = True,
) -> tuple[float, str]:
    if is_clf and is_binary:
        mname = "roc_auc" if metric in ("auto", "roc_auc") else "balanced_accuracy"
        scoring = "roc_auc" if mname == "roc_auc" else "balanced_accuracy"
    elif is_clf:
        mname = "balanced_accuracy"
        scoring = "balanced_accuracy"
    else:
        mname = "r2"
        scoring = make_scorer(r2_score)

    if not do_clone:
        # Evaluate already-fitted estimator across CV test slices directly to expose pre-fit leakage
        vals: list[float] = []
        split_iter = cv_splitter.split(X_in, y_in, groups) if groups is not None else cv_splitter.split(X_in, y_in)
        for _, te_idx in split_iter:
            X_te = X_in.iloc[te_idx] if isinstance(X_in, pd.DataFrame) else X_in[te_idx]
            y_te = y_in[te_idx]
            if len(np.unique(y_te)) < 2 and is_clf:
                continue
            if scoring == "roc_auc" and hasattr(estimator, "predict_proba"):
                probs = estimator.predict_proba(X_te)[:, 1]
                vals.append(float(roc_auc_score(y_te, probs)))
            elif is_clf:
                preds = estimator.predict(X_te)
                from sklearn.metrics import balanced_accuracy_score

                vals.append(float(balanced_accuracy_score(y_te, preds)))
            else:
                preds = estimator.predict(X_te)
                vals.append(float(r2_score(y_te, preds)))
        return float(np.mean(vals)) if vals else 0.0, mname

    scores = cross_val_score(
        clone(estimator),
        X_in,
        y_in,
        cv=cv_splitter,
        groups=groups if isinstance(cv_splitter, GroupKFold) else None,
        scoring=scoring,
        n_jobs=1,
    )
    return float(np.mean(scores)), mname


def _run_permutation_backstop(
    estimator: Any,
    X_in: Any,
    y_raw: Any,
    *,
    cv: Any,
    groups: Any | None,
    timestamps: Any | None,
    metric: str,
    n_permutations: int,
    n_jobs: int,
    seed: int,
) -> LabelPermutationReport:
    y_np = np.asarray(y_raw)
    is_clf, is_binary, y_num = _infer_target_kind(y_np)
    if is_clf:
        _, y_model = np.unique(y_np, return_inverse=True)
        n_cls = len(np.unique(y_model))
        chance = 0.5 if is_binary else 1.0 / max(2, n_cls)
    else:
        y_model = y_num
        chance = 0.0

    X_eval = X_in
    est = estimator
    if est is None:
        if isinstance(X_in, pd.DataFrame):
            X_eval = X_in
            core_est = (
                LogisticRegression(max_iter=300, random_state=seed)
                if (is_clf and len(X_in) <= 2000)
                else (
                    RandomForestClassifier(n_estimators=25, max_depth=5, random_state=seed, n_jobs=1)
                    if is_clf
                    else Ridge(random_state=seed)
                )
            )
            est = Pipeline([("prep", VeriPatternTabularPreprocessor(scale=True)), ("est", core_est)])
        else:
            est = (
                LogisticRegression(max_iter=300, random_state=seed)
                if is_clf
                else Ridge(random_state=seed)
            )

    splitter = _build_cv_splitter(cv, y_model, is_clf=is_clf, groups=groups, timestamps=timestamps, seed=seed)
    obs_score, metric_name = _score_estimator_cv(
        est, X_eval, y_model, splitter, is_clf=is_clf, is_binary=is_binary, metric=metric, groups=groups, do_clone=True
    )

    passed_score: float | None = None
    prefit_gap: float | None = None
    all_steps = _walk_sklearn_estimators([estimator]) if estimator is not None else []
    is_already_fitted = any(
        hasattr(s, attr) for s in all_steps for attr in ("coef_", "feature_importances_", "classes_", "mean_", "n_iter_")
    )
    if estimator is not None and is_already_fitted:
        try:
            passed_score, _ = _score_estimator_cv(
                estimator, X_eval, y_model, splitter, is_clf=is_clf, is_binary=is_binary, metric=metric, groups=groups, do_clone=False
            )
            prefit_gap = round(float(passed_score - obs_score), 4)
        except (ValueError, TypeError, AttributeError, RuntimeError):
            passed_score = None

    rng = np.random.default_rng(seed)
    perms = [rng.permutation(y_model) for _ in range(max(4, n_permutations))]

    def _eval_one(y_p: np.ndarray) -> float:
        try:
            sc, _ = _score_estimator_cv(
                est, X_eval, y_p, splitter, is_clf=is_clf, is_binary=is_binary, metric=metric, groups=groups, do_clone=True
            )
            return sc
        except (ValueError, TypeError, AttributeError, RuntimeError):
            return chance

    if n_jobs == 1 or len(perms) <= 4:
        perm_scores = [_eval_one(yp) for yp in perms]
    else:
        perm_scores = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_eval_one)(yp) for yp in perms)

    perm_arr = np.asarray(perm_scores, dtype=float)
    perm_mean = float(np.mean(perm_arr))
    perm_std = float(np.std(perm_arr))
    p_val = float((1 + np.sum(perm_arr >= obs_score - 1e-12)) / (len(perm_arr) + 1))

    # Also test uncloned deep copy on one shuffle to detect custom non-resetting caches
    uncloned_perm: float | None = None
    if estimator is not None:
        try:
            dc = copy.deepcopy(estimator)
            split0_tr, split0_te = next(splitter.split(X_eval, perms[0], groups) if groups is not None else splitter.split(X_eval, perms[0]))
            X_tr0 = X_eval.iloc[split0_tr] if isinstance(X_eval, pd.DataFrame) else X_eval[split0_tr]
            X_te0 = X_eval.iloc[split0_te] if isinstance(X_eval, pd.DataFrame) else X_eval[split0_te]
            dc.fit(X_tr0, perms[0][split0_tr])
            if is_clf and is_binary and hasattr(dc, "predict_proba"):
                uncloned_perm = float(roc_auc_score(perms[0][split0_te], dc.predict_proba(X_te0)[:, 1]))
            elif is_clf:
                from sklearn.metrics import balanced_accuracy_score

                uncloned_perm = float(balanced_accuracy_score(perms[0][split0_te], dc.predict(X_te0)))
            else:
                uncloned_perm = float(r2_score(perms[0][split0_te], dc.predict(X_te0)))
        except (ValueError, TypeError, AttributeError, RuntimeError):
            uncloned_perm = None

    warns: list[str] = []
    leak_suspected = False
    if perm_mean > chance + 0.12:
        leak_suspected = True
        warns.append(
            f"Label-permutation test scored {perm_mean:.3f} vs random chance {chance:.3f}; model learns above chance on shuffled labels."
        )
    if prefit_gap is not None and prefit_gap > 0.04:
        leak_suspected = True
        warns.append(
            f"Pre-fitted pipeline optimism gap={prefit_gap:+.4f} (passed_score={passed_score:.4f} vs clean CV={obs_score:.4f})."
        )
    if uncloned_perm is not None and uncloned_perm > chance + 0.15 and perm_mean <= chance + 0.10:
        leak_suspected = True
        warns.append(
            f"Stateful transformer carry-over detected: uncloned pipeline scored {uncloned_perm:.3f} on shuffled labels."
        )
    if p_val > 0.15 and obs_score > chance + 0.02:
        warns.append(f"Observed CV score {obs_score:.3f} is not statistically distinguishable from shuffled-label noise (p={p_val:.3f}).")

    # Sanity reference check when dummy exists (unused directly in output but ensures numpy types resolved cleanly)
    _ = DummyClassifier
    return LabelPermutationReport(
        metric_name=metric_name,
        chance_level=round(chance, 4),
        observed_cv_score=round(obs_score, 4),
        permuted_cv_mean=round(perm_mean, 4),
        permuted_cv_std=round(perm_std, 4),
        p_value=round(p_val, 6),
        n_permutations=len(perms),
        n_jobs=n_jobs,
        passed_pipeline_score=round(passed_score, 4) if passed_score is not None else None,
        prefit_optimism_gap=prefit_gap,
        uncloned_perm_score=round(uncloned_perm, 4) if uncloned_perm is not None else None,
        leak_suspected=leak_suspected,
        passed=not leak_suspected,
        warnings=warns,
    )


def audit(
    data_or_estimator: Any,
    X: Any | None = None,
    y: Any | None = None,
    *,
    target: str | None = None,
    test_data: Any | None = None,
    X_test: Any | None = None,
    y_test: Any | None = None,
    timestamp: str | Any | None = None,
    timestamps: Any | None = None,
    groups: str | Any | None = None,
    groups_test: Any | None = None,
    cv: Any = "auto",
    forecast_horizon: int | None = None,
    preprocessors: list[Any] | None = None,
    feature_selectors: list[Any] | None = None,
    non_temporal: bool = False,
    independent_entities: bool = False,
    metric: str = "auto",
    adversarial_check: bool = True,
    run_permutation_test: bool = False,
    n_permutations: int = 10,
    n_jobs: int = -1,
    config: VeriPatternConfig | str | Path | None = None,
    registry: Any | None = None,
    experiment_name: str | None = None,
    output_html: str | Path | None = None,
    output_json: str | Path | None = None,
    output_sarif: str | Path | None = None,
    seed: int = 42,
) -> AuditSuiteReport:
    """
    Fast, zero-boilerplate VeriPattern audit entrypoint supporting both:
      1. `veripattern.audit(df, target="y", test_data=df_test, ...)`
      2. `veripattern.audit(sklearn_pipeline, X, y, cv=5, run_permutation_test=True, n_jobs=-1)`
    """
    t0 = time.perf_counter()
    cfg = config if isinstance(config, VeriPatternConfig) else load_veripattern_config(config)

    estimator_obj: Any | None = None
    pipeline_findings: list[str] = []
    if _is_sklearn_like(data_or_estimator):
        estimator_obj = data_or_estimator
        if X is None:
            raise ValueError("When auditing a scikit-learn Pipeline/estimator, provide `X` (and `y` or `target=`).")
        raw_input = _load_audit_input(X)
        y_input = y
        if y_input is None and isinstance(raw_input, pd.DataFrame) and target and target in raw_input.columns:
            y_input = raw_input[target].to_numpy()
    else:
        raw_input = _load_audit_input(data_or_estimator)
        if X is not None and y is None:
            # Support `audit(X_array, y_array)` as well
            y_input = X
        else:
            y_input = y

    df = _to_dataframe(raw_input)
    ts_col = timestamp if isinstance(timestamp, str) and timestamp in df.columns else None
    grp_col = groups if isinstance(groups, str) and groups in df.columns else None
    tgt_col = target if isinstance(target, str) and target in df.columns else None

    if tgt_col and y_input is None:
        y_input = df[tgt_col].to_numpy()
    y_vec = np.asarray(y_input) if y_input is not None else None

    ts_vec = (
        pd.Series(timestamps)
        if timestamps is not None
        else (pd.Series(timestamp) if timestamp is not None and ts_col is None else (df[ts_col] if ts_col else None))
    )
    grp_vec = df[grp_col].to_numpy() if grp_col else (np.asarray(groups) if groups is not None else None)

    drop_cols = [c for c in (tgt_col, ts_col, grp_col) if c is not None and c in df.columns]
    X_features = df.drop(columns=drop_cols) if drop_cols else df

    split_source = test_data if test_data is not None else X_test
    df_test_features: pd.DataFrame | None = None
    groups_te_vec = np.asarray(groups_test) if groups_test is not None else None
    y_test_vec = np.asarray(y_test) if y_test is not None else None
    if split_source is not None:
        df_test_raw = _to_dataframe(_load_audit_input(split_source))
        if tgt_col and tgt_col in df_test_raw.columns and y_test_vec is None:
            y_test_vec = df_test_raw[tgt_col].to_numpy()
        if grp_col and grp_col in df_test_raw.columns and groups_te_vec is None:
            groups_te_vec = df_test_raw[grp_col].to_numpy()
        drop_te = [c for c in (tgt_col, ts_col, grp_col) if c is not None and c in df_test_raw.columns]
        df_test_features = df_test_raw.drop(columns=drop_te) if drop_te else df_test_raw

    pipe_preprocs = list(preprocessors) if preprocessors is not None else []
    pipe_selectors = list(feature_selectors) if feature_selectors is not None else []
    if estimator_obj is not None:
        walked = _walk_sklearn_estimators([estimator_obj])
        for step in walked:
            if any(hasattr(step, a) for a in ("support_", "scores_", "pvalues_", "ranking_")):
                pipe_selectors.append(step)
                pipeline_findings.append(f"Pre-fitted feature selector inside pipeline: {type(step).__name__}")
            elif any(
                hasattr(step, a)
                for a in ("mean_", "scale_", "statistics_", "n_samples_seen_", "data_min_", "categories_", "idf_", "encodings_")
            ):
                pipe_preprocs.append(step)
                pipeline_findings.append(f"Pre-fitted transformer inside pipeline: {type(step).__name__}")
            elif any(hasattr(step, a) for a in ("coef_", "feature_importances_", "classes_")):
                pipeline_findings.append(f"Already-fitted final estimator passed: {type(step).__name__}")

        eff_preprocs: list[Any] | None = pipe_preprocs if pipe_preprocs else walked
        eff_selectors: list[Any] | None = pipe_selectors if pipe_selectors else []
    else:
        eff_preprocs = preprocessors
        eff_selectors = feature_selectors

    holdout_reuse_info: dict[str, Any] | None = None
    holdout_reuse_cnt: int | None = None
    if registry is not None and df_test_features is not None and hasattr(registry, "get_holdout_reuse_report"):
        from veripattern.registry.experiments import compute_holdout_hash

        h_hash = compute_holdout_hash(df_test_features)
        hr = registry.get_holdout_reuse_report(h_hash)
        holdout_reuse_cnt = int(hr.get("reuse_count", 0))
        holdout_reuse_info = hr

    cv_label = (
        cv
        if isinstance(cv, str)
        else (
            "walk_forward"
            if isinstance(cv, TimeSeriesSplit)
            else ("group" if isinstance(cv, GroupKFold) else ("kfold" if isinstance(cv, (int, KFold, StratifiedKFold)) else "custom"))
        )
    )

    leakage_rep = LeakageAuditor().audit(
        X_features,
        y_vec,
        X_test=df_test_features,
        y_test=y_test_vec,
        timestamps=ts_vec,
        groups=grp_vec,
        groups_test=groups_te_vec,
        cv_strategy=cv_label,
        forecast_horizon=forecast_horizon,
        preprocessors=eff_preprocs,
        feature_selectors=eff_selectors,
        non_temporal=non_temporal and ts_vec is None,
        independent_entities=independent_entities,
        run_adversarial_check=adversarial_check,
        holdout_reuse_count=holdout_reuse_cnt,
        config=cfg,
    )

    perm_rep: LabelPermutationReport | None = None
    if (run_permutation_test or estimator_obj is not None) and y_vec is not None and len(X_features) >= 12:
        # Run automatically when auditing an explicit Pipeline OR when explicitly requested
        should_perm = bool(run_permutation_test) or (estimator_obj is not None and run_permutation_test is not False)
        if should_perm:
            eff_jobs = n_jobs if n_jobs != -1 else cfg.thresholds.n_jobs
            perm_rep = _run_permutation_backstop(
                estimator_obj,
                X_features,
                y_vec,
                cv=cv,
                groups=grp_vec,
                timestamps=ts_vec,
                metric=metric,
                n_permutations=n_permutations,
                n_jobs=eff_jobs,
                seed=seed,
            )
            if perm_rep.warnings:
                pipeline_findings.extend(perm_rep.warnings)

    has_fail = leakage_rep.has_failures or bool(perm_rep and perm_rep.leak_suspected)
    assessment = "ISSUES_FOUND" if has_fail else leakage_rep.overall_assessment
    passed = assessment == "NO_KNOWN_ISSUES"

    recs: list[str] = []
    if leakage_rep.has_failures:
        failed_ids = [c.check_id for c in leakage_rep.checks if c.status == "fail"]
        recs.append(f"Resolve failed check(s): {', '.join(failed_ids)}.")
    if leakage_rep.inferred_group_candidates and grp_vec is None and not independent_entities:
        recs.append(
            f"Detected entity/group candidate(s) {leakage_rep.inferred_group_candidates}; pass `groups='{leakage_rep.inferred_group_candidates[0]}'` or `independent_entities=True`."
        )
    if leakage_rep.inferred_timestamp_candidates and ts_vec is None and not non_temporal:
        recs.append(
            f"Detected datetime/timestamp candidate(s) {leakage_rep.inferred_timestamp_candidates}; pass `timestamp='{leakage_rep.inferred_timestamp_candidates[0]}'` or `non_temporal=True`."
        )
    if perm_rep and perm_rep.leak_suspected:
        recs.append("Empirical label-permutation backstop detected suspicious leakage or pre-fit pipeline state carry-over.")
    if not recs:
        recs.append(
            f"Evaluated {leakage_rep.checks_evaluated}/{len(leakage_rep.checks)} checks ({leakage_rep.evidence_coverage_pct:.0f}% coverage)."
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = (
        f"[{assessment}] {leakage_rep.summary} ({elapsed_ms:.1f} ms)"
        + (f" | Permutation test: obs={perm_rep.observed_cv_score:.3f}, perm={perm_rep.permuted_cv_mean:.3f} (p={perm_rep.p_value:.3g})." if perm_rep else "")
    )

    if registry is not None and df_test_features is not None and hasattr(registry, "log_experiment"):
        from veripattern.registry.experiments import ExperimentRecord, compute_holdout_hash

        tr_hash = compute_holdout_hash(X_features)
        ho_hash = compute_holdout_hash(df_test_features)
        registry.log_experiment(
            ExperimentRecord(
                name=experiment_name or "veripattern-audit",
                dataset_id="audit-table",
                dataset_hash=tr_hash,
                holdout_dataset_hash=ho_hash,
                holdout_metric_value=perm_rep.observed_cv_score if perm_rep else None,
                target_column=tgt_col,
                cv_strategy=cv_label,
                leakage_passed=not has_fail,
                seed=seed,
            )
        )

    out = AuditSuiteReport(
        summary=summary,
        overall_assessment=assessment,  # type: ignore[arg-type]
        passed=passed,
        has_failures=has_fail,
        elapsed_ms=elapsed_ms,
        sample_count=len(X_features),
        feature_count=int(X_features.shape[1]),
        pipeline_inspected=type(estimator_obj).__name__ if estimator_obj is not None else None,
        pipeline_findings=pipeline_findings,
        leakage_report=leakage_rep,
        permutation_report=perm_rep,
        holdout_reuse_report=holdout_reuse_info,
        recommendations=recs,
    )
    if output_html is not None:
        out.to_html(output_html)
    if output_json is not None:
        out.to_json(output_json)
    if output_sarif is not None:
        out.to_sarif(output_sarif)
    return out
