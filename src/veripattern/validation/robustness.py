"""Lightweight offline Cross-Index Transfer & Unified Walk-Forward/Placebo/Overfitting Verdict Suite."""

from __future__ import annotations

import copy
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler

from veripattern.adapters.integrations import VeriPatternTabularPreprocessor
from veripattern.leakage.auditor import LeakageAuditor, LeakageAuditReport
from veripattern.transfer.engine import PurgedEmbargoedSplit
from veripattern.validation.engine import deflated_performance_probability
from veripattern.validation.placebo import PlaceboBaselineReport, PlaceboValidator


class CrossIndexSliceResult(BaseModel):
    """Per-index out-of-sample generalization metric comparing trained model vs majority/mean baseline."""

    index_name: str
    sample_count: int
    metric_name: str
    baseline_score: float
    model_score: float
    delta_vs_baseline: float
    generalized: bool


class CrossIndexTransferReport(BaseModel):
    """Cross-index generalization test: train strictly on one index, evaluate on N-1 held-out indices."""

    train_index: str
    test_indices: list[str]
    metric_name: str
    in_sample_train_score: float
    mean_out_of_index_score: float
    worst_out_of_index_score: float
    generalization_rate: float
    generalizes_across_indices: bool
    results: list[CrossIndexSliceResult] = Field(default_factory=list)
    summary: str


class RobustnessVerdictReport(BaseModel):
    """Machine-readable offline validation verdict combining purged CV, leakage audit, overfitting, placebos & cross-index transfer."""

    verdict: Literal["PASS", "WARN", "FAIL"]
    passes_purged_cv: bool
    passes_leakage_audit: bool
    passes_overfitting_check: bool
    beats_all_placebos: bool
    generalizes_across_indices: bool | None = None
    cv_strategy: str
    used_folds_count: int
    purged_overlap_rows: int = 0
    embargoed_rows: int = 0
    real_cv_score: float
    metric_name: str
    overfitting_metrics: dict[str, float] = Field(default_factory=dict)
    leakage_report: LeakageAuditReport
    placebo_report: PlaceboBaselineReport
    cross_index_report: CrossIndexTransferReport | None = None
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    summary: str

    def _repr_html_(self) -> str:
        return self.leakage_report._repr_html_()


def _unpack_index_dataset(item: Any, target_col: str | None) -> tuple[pd.DataFrame | np.ndarray, np.ndarray]:
    if isinstance(item, tuple) and len(item) == 2:
        X_i, y_i = item
        df_i = X_i.copy() if isinstance(X_i, pd.DataFrame) else np.asarray(X_i, dtype=float)
        return df_i, np.asarray(y_i)
    if isinstance(item, pd.DataFrame):
        if target_col is None or target_col not in item.columns:
            raise ValueError(f"Cross-index DataFrame requires target='{target_col}' column.")
        return item.drop(columns=[target_col]).copy(), item[target_col].to_numpy()
    raise TypeError("Each cross-index entry must be `(X, y)` or a DataFrame containing `target`.")


def evaluate_cross_index_transfer(
    datasets: dict[str, Any],
    *,
    train_index: str | None = None,
    target: str | None = None,
    estimator: Any = None,
    task_type: Literal["auto", "classification", "regression"] = "auto",
    min_generalization_rate: float = 0.75,
    min_delta_vs_baseline: float = 0.01,
    seed: int = 42,
) -> CrossIndexTransferReport:
    """
    Train strictly on one market/entity index (e.g. 'SP500') and test generalization on the
    remaining N-1 indices (e.g. 'NASDAQ', 'DAX', 'NIFTY50', 'NIKKEI') without refitting.
    """
    if len(datasets) < 2:
        raise ValueError("evaluate_cross_index_transfer requires at least 2 named index datasets.")
    tr_key = train_index or next(iter(datasets))
    if tr_key not in datasets:
        raise KeyError(f"train_index '{tr_key}' not in datasets {list(datasets.keys())}.")
    te_keys = [k for k in datasets if k != tr_key]

    X_tr_raw, y_tr = _unpack_index_dataset(datasets[tr_key], target)
    if task_type == "classification":
        is_clf = True
    elif task_type == "regression":
        is_clf = False
    else:
        uniq = np.unique(y_tr)
        is_clf = y_tr.dtype.kind in ("U", "S", "O", "b") or (
            len(uniq) <= 10 and np.all(np.equal(np.mod(np.asarray(uniq, dtype=float), 1), 0))
        )

    if isinstance(X_tr_raw, pd.DataFrame):
        prep = VeriPatternTabularPreprocessor(scale=False, add_missing_indicators=True)
        X_tr_num = prep.fit_transform(X_tr_raw)
    else:
        prep = None
        X_tr_num = np.nan_to_num(np.asarray(X_tr_raw, dtype=float), nan=0.0)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_num)

    if estimator is not None:
        try:
            mdl = clone(estimator)
        except (TypeError, AttributeError):
            mdl = copy.deepcopy(estimator)
    else:
        mdl = LogisticRegression(max_iter=400, random_state=seed) if is_clf else Ridge(alpha=1.0)
    mdl.fit(X_tr_s, y_tr)
    pred_in = mdl.predict(X_tr_s)
    metric_name = "accuracy" if is_clf else "r2"
    in_sample = float(accuracy_score(y_tr, pred_in) if is_clf else r2_score(y_tr, pred_in))

    # Majority / mean baseline learned ONLY on train_index
    if is_clf:
        vals, counts = np.unique(y_tr, return_counts=True)
        tr_dummy_val = vals[int(np.argmax(counts))]
    else:
        tr_dummy_val = float(np.mean(y_tr))

    results: list[CrossIndexSliceResult] = []
    for k in te_keys:
        X_k_raw, y_k = _unpack_index_dataset(datasets[k], target)
        if prep is not None:
            if not isinstance(X_k_raw, pd.DataFrame):
                raise TypeError(f"Expected DataFrame for index '{k}' matching training DataFrame.")
            X_k_num = prep.transform(X_k_raw)
        else:
            X_k_num = np.nan_to_num(np.asarray(X_k_raw, dtype=float), nan=0.0)
        X_k_s = scaler.transform(X_k_num)
        pred_k = mdl.predict(X_k_s)
        dummy_k = np.full(len(y_k), tr_dummy_val)
        if is_clf:
            sc_m = float(accuracy_score(y_k, pred_k))
            sc_b = float(accuracy_score(y_k, dummy_k))
        else:
            sc_m = float(r2_score(y_k, pred_k))
            sc_b = float(r2_score(y_k, dummy_k))
        delta = sc_m - sc_b
        gen_ok = delta >= min_delta_vs_baseline and (sc_m > 0.5 if is_clf else sc_m > 0.0)
        results.append(
            CrossIndexSliceResult(
                index_name=k,
                sample_count=len(y_k),
                metric_name=metric_name,
                baseline_score=round(sc_b, 4),
                model_score=round(sc_m, 4),
                delta_vs_baseline=round(delta, 4),
                generalized=bool(gen_ok),
            )
        )

    out_scores = [r.model_score for r in results]
    gen_rate = sum(1 for r in results if r.generalized) / max(1, len(results))
    generalizes = gen_rate >= min_generalization_rate
    summary = (
        f"Cross-index transfer from '{tr_key}' to {len(te_keys)} indices ({te_keys}): "
        f"mean {metric_name}={np.mean(out_scores):.4f}, worst={min(out_scores):.4f}, "
        f"generalization_rate={gen_rate:.0%} -> {'GENERALIZES' if generalizes else 'OVERFIT_RISK'}."
    )
    return CrossIndexTransferReport(
        train_index=tr_key,
        test_indices=te_keys,
        metric_name=metric_name,
        in_sample_train_score=round(in_sample, 4),
        mean_out_of_index_score=round(float(np.mean(out_scores)), 4),
        worst_out_of_index_score=round(float(min(out_scores)), 4),
        generalization_rate=round(gen_rate, 4),
        generalizes_across_indices=generalizes,
        results=results,
        summary=summary,
    )


def validate_series(
    data: pd.DataFrame | np.ndarray,
    *,
    target: str | np.ndarray,
    timestamp: str | Any | None = None,
    label_end_times: str | Any | None = None,
    groups: str | Any | None = None,
    estimator: Any = None,
    task: Literal["auto", "classification", "regression"] = "auto",
    n_splits: int = 5,
    purge_samples: int = 0,
    embargo_samples: int = 0,
    embargo_pct: float = 0.01,
    n_trials: int = 1,
    n_placebo: int = 20,
    shift_steps: tuple[int, ...] = (1, 3, 5),
    cross_index_datasets: dict[str, Any] | None = None,
    train_index: str | None = None,
    forecast_horizon: int | None = None,
    seed: int = 42,
) -> RobustnessVerdictReport:
    """
    Lightweight, 100% offline numpy/pandas validation suite running:
      1. Purged + embargoed walk-forward CV with overlapping label spans (`label_end_times`)
      2. Automatic 10-point leakage checks on feature table & timestamps
      3. Multiple-testing & overfitting correction (`n_trials` Deflated Sharpe / Probability)
      4. Placebo baselines (shuffled labels, time-shifted labels, random entry)
      5. Optional Cross-Index Transfer test (train on 1 index -> test on 4+ others)
    Returns a clean machine-readable Verdict (`PASS` | `WARN` | `FAIL`).
    """
    if isinstance(data, pd.DataFrame):
        df = data.copy()
        tgt_col = target if isinstance(target, str) else None
        ts_col = timestamp if isinstance(timestamp, str) and timestamp in df.columns else None
        end_col = label_end_times if isinstance(label_end_times, str) and label_end_times in df.columns else None
        grp_col = groups if isinstance(groups, str) and groups in df.columns else None
        y_vec = df[tgt_col].to_numpy() if tgt_col else np.asarray(target)
        ts_vec = df[ts_col] if ts_col else timestamp
        end_vec = df[end_col] if end_col else label_end_times
        grp_vec = df[grp_col].to_numpy() if grp_col else (np.asarray(groups) if groups is not None else None)
        drop_cols = [c for c in (tgt_col, ts_col, end_col, grp_col) if c and c in df.columns]
        X_in: pd.DataFrame | np.ndarray = df.drop(columns=drop_cols)
    else:
        X_in = np.asarray(data, dtype=float)
        y_vec = np.asarray(target)
        ts_vec = timestamp
        end_vec = label_end_times
        grp_vec = np.asarray(groups) if groups is not None else None

    if task == "classification":
        is_clf = True
    elif task == "regression":
        is_clf = False
    else:
        uniq = np.unique(y_vec)
        is_clf = y_vec.dtype.kind in ("U", "S", "O", "b") or (
            len(uniq) <= 10 and np.all(np.equal(np.mod(np.asarray(uniq, dtype=float), 1), 0))
        )

    splitter = PurgedEmbargoedSplit(
        n_splits=n_splits,
        purge_samples=purge_samples,
        embargo_samples=embargo_samples,
        embargo_pct=embargo_pct,
        require_timestamps=ts_vec is not None,
    )
    splits = list(splitter.split(X_in, y_vec, groups=grp_vec, timestamps=ts_vec, label_end_times=end_vec))
    split_meta = getattr(splitter, "last_meta_", {})

    # 1. Compute real purged walk-forward fold scores & deltas vs trivial baseline
    fold_deltas: list[float] = []
    fold_scores: list[float] = []
    for tr, te in splits:
        if isinstance(X_in, pd.DataFrame):
            prep = VeriPatternTabularPreprocessor(scale=False, add_missing_indicators=True)
            X_tr_num = prep.fit_transform(X_in.iloc[tr])
            X_te_num = prep.transform(X_in.iloc[te])
        else:
            X_tr_num = np.nan_to_num(X_in[tr], nan=0.0)
            X_te_num = np.nan_to_num(X_in[te], nan=0.0)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_num)
        X_te_s = sc.transform(X_te_num)
        y_tr, y_te = y_vec[tr], y_vec[te]
        if estimator is not None:
            try:
                mdl = clone(estimator)
            except (TypeError, AttributeError):
                mdl = copy.deepcopy(estimator)
        else:
            mdl = LogisticRegression(max_iter=400, random_state=seed) if is_clf else Ridge(alpha=1.0)
        mdl.fit(X_tr_s, y_tr)
        pred = mdl.predict(X_te_s)
        if is_clf:
            vals, counts = np.unique(y_tr, return_counts=True)
            base_pred = np.full(len(y_te), vals[int(np.argmax(counts))])
            sc_m = float(accuracy_score(y_te, pred))
            sc_b = float(accuracy_score(y_te, base_pred))
        else:
            base_pred = np.full(len(y_te), float(np.mean(y_tr)))
            sc_m = float(r2_score(y_te, pred))
            sc_b = float(r2_score(y_te, base_pred))
        fold_scores.append(sc_m)
        fold_deltas.append(sc_m - sc_b)

    real_cv_score = round(float(np.mean(fold_scores)), 4)
    first_tr, first_te = splits[-1]
    X_aud_tr = X_in.iloc[first_tr] if isinstance(X_in, pd.DataFrame) else X_in[first_tr]
    X_aud_te = X_in.iloc[first_te] if isinstance(X_in, pd.DataFrame) else X_in[first_te]
    g_aud_tr = grp_vec[first_tr] if grp_vec is not None else None
    g_aud_te = grp_vec[first_te] if grp_vec is not None else None
    ts_aud_tr = pd.Series(ts_vec).iloc[first_tr] if ts_vec is not None else None

    # 2. Automatic leakage audit on table & timestamps
    leak_rep = LeakageAuditor().audit(
        X_aud_tr,
        y_vec[first_tr],
        X_test=X_aud_te,
        timestamps=ts_aud_tr,
        groups=g_aud_tr,
        groups_test=g_aud_te,
        cv_strategy="purged_walk_forward",
        forecast_horizon=forecast_horizon,
        preprocessors=[] if estimator is None else [estimator],
        feature_selectors=[],
        independent_entities=grp_vec is None,
        non_temporal=ts_vec is None,
    )

    # 3. Multiple-testing / Overfitting correction across n_trials
    overfit_metrics = deflated_performance_probability(fold_deltas, n_trials=n_trials)
    passes_overfit = bool(np.mean(fold_deltas) > 0.0 and overfit_metrics["deflated_probability"] >= 0.70)

    # 4. Placebo & shuffle baselines
    placebo_rep = PlaceboValidator().evaluate(
        X_in,
        y_vec,
        splits=splits,
        estimator=estimator,
        is_clf=is_clf,
        n_placebo=n_placebo,
        shift_steps=shift_steps,
        seed=seed,
    )

    # 5. Optional Cross-Index Transfer (train 1 -> test on N-1 others)
    cross_rep: CrossIndexTransferReport | None = None
    gen_ok: bool | None = None
    if cross_index_datasets is not None:
        cross_rep = evaluate_cross_index_transfer(
            cross_index_datasets,
            train_index=train_index,
            target=target if isinstance(target, str) else None,
            estimator=estimator,
            task_type=task,
            seed=seed,
        )
        gen_ok = cross_rep.generalizes_across_indices

    blocking: list[str] = []
    warns: list[str] = []
    passes_purged = len(splits) >= 2
    passes_leak = not leak_rep.has_failures

    if not passes_purged:
        blocking.append("Fewer than 2 valid purged walk-forward folds remained.")
    if not passes_leak:
        blocking.append("Automatic leakage audit failed on feature table / timestamps.")
    elif leak_rep.overall_assessment == "INSUFFICIENT_EVIDENCE":
        warns.append(f"Leakage audit incomplete: missing {', '.join(leak_rep.missing_inputs)}")
    if not placebo_rep.beats_all_placebos:
        blocking.append(f"Model failed placebo baseline comparison ({placebo_rep.summary}).")
    if placebo_rep.leakage_on_shuffle_warning:
        blocking.append("High score observed on shuffled labels—strong indicator of feature pipeline leakage.")
    if gen_ok is False:
        blocking.append(f"Failed cross-index generalization ({cross_rep.summary if cross_rep else ''}).")
    if not passes_overfit:
        warns.append(
            f"Overfitting / multiple-testing penalty (n_trials={n_trials}): "
            f"deflated_probability={overfit_metrics['deflated_probability']:.3f} (< 0.70)."
        )

    verdict: Literal["PASS", "WARN", "FAIL"] = "FAIL" if blocking else ("WARN" if warns else "PASS")
    metric_name = "accuracy" if is_clf else "r2"
    summary = (
        f"Verdict={verdict} | Purged WF ({len(splits)} folds, purged={split_meta.get('purged_overlap_rows', 0)}, "
        f"embargoed={split_meta.get('embargoed_rows', 0)}): {metric_name}={real_cv_score:.4f} | "
        f"Placebo={placebo_rep.beats_all_placebos} | DeflatedProb(trials={n_trials})={overfit_metrics['deflated_probability']:.3f}"
        + (f" | CrossIndex={cross_rep.generalization_rate:.0%}" if cross_rep else "")
    )
    return RobustnessVerdictReport(
        verdict=verdict,
        passes_purged_cv=passes_purged,
        passes_leakage_audit=passes_leak,
        passes_overfitting_check=passes_overfit,
        beats_all_placebos=placebo_rep.beats_all_placebos,
        generalizes_across_indices=gen_ok,
        cv_strategy="purged_walk_forward",
        used_folds_count=len(splits),
        purged_overlap_rows=int(split_meta.get("purged_overlap_rows", 0)),
        embargoed_rows=int(split_meta.get("embargoed_rows", 0)),
        real_cv_score=real_cv_score,
        metric_name=metric_name,
        overfitting_metrics=overfit_metrics,
        leakage_report=leak_rep,
        placebo_report=placebo_rep,
        cross_index_report=cross_rep,
        blocking_reasons=blocking,
        warnings=warns,
        summary=summary,
    )
