"""Comprehensive 10-check ML data & evaluation leakage auditor with explicit not-evaluated status semantics."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

_TARGET_NAME_PATTERNS = re.compile(
    r"(^|_)(target|label|y_true|ground_truth|outcome|leak|leaked|churned_flag|default_flag)($|_)",
    re.IGNORECASE,
)
_FUTURE_NAME_PATTERNS = re.compile(
    r"(^|_)(future|lead|next_step|next_day|next_month|t_plus_|post_event|post_treatment|after_)(_|$|[0-9])",
    re.IGNORECASE,
)
_ROLLING_COL_PATTERNS = re.compile(r"(_lag_?\d+|_roll_|rolling_mean|rolling_std|window_\d+)", re.IGNORECASE)


def _walk_sklearn_estimators(objs: list[Any] | None) -> list[Any]:
    """Recursively expand Pipeline and ColumnTransformer hierarchies so nested fitted steps are never missed."""
    visited: list[Any] = []
    stack = list(objs or [])
    seen_ids: set[int] = set()
    while stack:
        obj = stack.pop(0)
        if obj is None or isinstance(obj, str) or id(obj) in seen_ids:
            continue
        seen_ids.add(id(obj))
        visited.append(obj)
        steps = getattr(obj, "steps", None)
        if isinstance(steps, (list, tuple)):
            stack.extend(step for _, step in steps)
        named_steps = getattr(obj, "named_steps", None)
        if isinstance(named_steps, dict) and not steps:
            stack.extend(named_steps.values())
        transformers = getattr(obj, "transformers_", None) or getattr(obj, "transformers", None)
        if isinstance(transformers, (list, tuple)):
            for item in transformers:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    stack.append(item[1])
    return visited


class LeakageCheckResult(BaseModel):
    """Outcome for one individual leakage diagnostic check."""

    check_id: str
    name: str
    status: Literal["pass", "warn", "fail", "not_evaluated"]
    severity: Literal["low", "medium", "high", "critical"]
    is_heuristic: bool = False
    required_inputs: list[str] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    plain_language_explanation: str
    remediation: str = ""


class LeakageAuditReport(BaseModel):
    """Structured audit summarizing all 10 ML leakage checks without silent pass-by-omission."""

    passed: bool
    has_failures: bool = False
    overall_assessment: Literal["NO_KNOWN_ISSUES", "ISSUES_FOUND", "INSUFFICIENT_EVIDENCE"]
    risk_level: Literal["low", "medium", "high", "critical", "unknown"]
    checks_evaluated: int = 0
    checks_not_evaluated: int = 0
    evidence_coverage_pct: float = 0.0
    missing_inputs: list[str] = Field(default_factory=list)
    heuristic_checks: list[str] = Field(default_factory=list)
    limitations_notice: str = (
        "LeakageAuditor runs deterministic and heuristic risk diagnostics; evaluated passing checks mean "
        "no known risk pattern was detected across supplied inputs, not mathematical proof that all leakage is absent."
    )
    checks: list[LeakageCheckResult] = Field(default_factory=list)
    flagged_columns: list[str] = Field(default_factory=list)
    overlap_metrics: dict[str, float] = Field(default_factory=dict)
    summary: str


def _to_dataframe(data: Any) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    arr = np.asarray(data)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr, columns=[f"f_{i}" for i in range(arr.shape[1])])


def _row_hashes(df: pd.DataFrame) -> list[str]:
    hashes: list[str] = []
    for row in df.itertuples(index=False, name=None):
        norm = tuple(
            round(float(v), 6) if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(float(v)) else str(v)
            for v in row
        )
        hashes.append(hashlib.sha256(repr(norm).encode("utf-8")).hexdigest())
    return hashes


def _sample_rows(arr: np.ndarray, max_rows: int = 1000) -> np.ndarray:
    if len(arr) <= max_rows:
        return arr
    idx = np.linspace(0, len(arr) - 1, num=max_rows, dtype=int)
    return arr[idx]


class LeakageAuditor:
    """
    Runs 10 deterministic & heuristic leakage diagnostics before model training or validation:
      1. Target leakage (proxy columns / near-identity correlation) [heuristic]
      2. Future information / reverse causality (names & timestamp ordering)
      3. Train/test row overlap
      4. Entity / group overlap across splits
      5. Duplicate / near-duplicate row inflation
      6. Global preprocessing before split (inspects nested sklearn Pipelines) [heuristic]
      7. Feature selection before split (inspects nested sklearn Pipelines) [heuristic]
      8. Oversampling / SMOTE synthetic neighbor leakage across splits [heuristic]
      9. Rolling-window temporal overlap under non-chronological CV [heuristic]
     10. Forecast horizon contamination [heuristic]

    Semantics:
      - `status="not_evaluated"` is emitted whenever required evidence (e.g., X_test, groups,
        timestamps, preprocessors, feature_selectors, forecast_horizon) is missing.
      - `passed=True` AND `overall_assessment="NO_KNOWN_ISSUES"` are emitted ONLY when zero checks
        failed AND zero checks were `not_evaluated`.
    """

    def audit(
        self,
        X: Any,
        y: Any | None = None,
        *,
        X_test: Any | None = None,
        y_test: Any | None = None,
        timestamps: Any | None = None,
        timestamp_column: str | None = None,
        target_column: str | None = None,
        groups: Any | None = None,
        groups_test: Any | None = None,
        cv_strategy: str = "auto",
        forecast_horizon: int | None = None,
        preprocessors: list[Any] | None = None,
        feature_selectors: list[Any] | None = None,
        preselected_on_full_data: bool = False,
        independent_entities: bool = False,
        non_temporal: bool = False,
        target_corr_threshold: float = 0.995,
        target_warn_threshold: float = 0.96,
        duplicate_warn_threshold: float = 0.05,
        duplicate_fail_threshold: float = 0.25,
    ) -> LeakageAuditReport:
        del y_test
        df = _to_dataframe(X)
        flagged_cols: set[str] = set()
        checks: list[LeakageCheckResult] = []
        overlap_metrics: dict[str, float] = {}

        ts_series: pd.Series | None = None
        if timestamps is not None:
            ts_series = pd.Series(timestamps)
        elif timestamp_column and timestamp_column in df.columns:
            ts_series = df[timestamp_column]
            df = df.drop(columns=[timestamp_column])

        if target_column and target_column in df.columns:
            if y is None:
                y = df[target_column].to_numpy()
            flagged_cols.add(target_column)
            df_features = df.drop(columns=[target_column])
        else:
            df_features = df

        num_df = df_features.select_dtypes(include=[np.number])

        # 1. Target leakage check [heuristic]
        suspicious_target_cols: list[str] = []
        extreme_corr_cols: list[dict[str, Any]] = []
        warn_corr_cols: list[dict[str, Any]] = []
        for col in df_features.columns:
            if _TARGET_NAME_PATTERNS.search(str(col)):
                suspicious_target_cols.append(str(col))
                flagged_cols.add(str(col))

        corr_evaluated = False
        if y is not None and not num_df.empty:
            y_np = np.asarray(y)
            y_arr = (
                np.asarray(y_np, dtype=float).ravel()
                if np.issubdtype(y_np.dtype, np.number)
                else pd.factorize(y_np)[0].astype(float)
            )
            if len(y_arr) == len(num_df) and np.std(y_arr) > 1e-12:
                corr_evaluated = True
                for col in num_df.columns:
                    vals = num_df[col].to_numpy(dtype=float)
                    mask = np.isfinite(vals) & np.isfinite(y_arr)
                    if mask.sum() >= 5 and np.std(vals[mask]) > 1e-12 and np.std(y_arr[mask]) > 1e-12:
                        corr = float(abs(np.corrcoef(vals[mask], y_arr[mask])[0, 1]))
                        if np.isfinite(corr):
                            if corr >= target_corr_threshold:
                                extreme_corr_cols.append({"column": str(col), "abs_corr": round(corr, 5)})
                                flagged_cols.add(str(col))
                            elif corr >= target_warn_threshold:
                                warn_corr_cols.append({"column": str(col), "abs_corr": round(corr, 5)})
                                flagged_cols.add(str(col))

        if suspicious_target_cols or extreme_corr_cols:
            checks.append(
                LeakageCheckResult(
                    check_id="target_leakage",
                    name="Target / Proxy Column Leakage",
                    status="fail",
                    severity="critical",
                    is_heuristic=True,
                    required_inputs=["X", "y"],
                    evidence={"name_hits": suspicious_target_cols, "extreme_correlations": extreme_corr_cols, "corr_evaluated": corr_evaluated},
                    plain_language_explanation=(
                        f"Detected probable target proxy columns ({suspicious_target_cols or [c['column'] for c in extreme_corr_cols]}). "
                        "A feature nearly identical to the outcome will inflate validation metrics unrealistically."
                    ),
                    remediation="Remove post-outcome targets/proxies and exclude post-event columns before splitting.",
                )
            )
        elif not corr_evaluated:
            checks.append(
                LeakageCheckResult(
                    check_id="target_leakage",
                    name="Target / Proxy Column Leakage",
                    status="not_evaluated",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["X", "y"],
                    missing_inputs=["y"] if y is None else ["numeric_features_for_correlation"],
                    evidence={"name_hits": [], "corr_evaluated": False},
                    plain_language_explanation=(
                        "Scanned feature names, but statistical feature-to-target correlation leakage could not be evaluated without target `y` or numeric variance."
                    ),
                    remediation="Supply target vector `y` to enable feature-target leakage correlation checks.",
                )
            )
        elif warn_corr_cols:
            checks.append(
                LeakageCheckResult(
                    check_id="target_leakage",
                    name="Target / Proxy Column Leakage",
                    status="warn",
                    severity="high",
                    is_heuristic=True,
                    required_inputs=["X", "y"],
                    evidence={"high_correlations": warn_corr_cols, "corr_evaluated": True},
                    plain_language_explanation=(
                        f"Features {warn_corr_cols} correlate very strongly with the target (|r| >= {target_warn_threshold}). "
                        "Verify these are genuine predictors observable at inference time rather than post-outcome proxies."
                    ),
                    remediation="Audit provenance of high-correlation features to confirm pre-outcome observability.",
                )
            )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="target_leakage",
                    name="Target / Proxy Column Leakage",
                    status="pass",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["X", "y"],
                    evidence={"corr_evaluated": True},
                    plain_language_explanation="No target-named columns or near-identity feature/target correlations detected.",
                )
            )

        # 2. Future information / reverse causality check
        future_name_hits = [str(c) for c in df_features.columns if _FUTURE_NAME_PATTERNS.search(str(c))]
        ts_issues: list[str] = []
        if ts_series is not None:
            parsed = pd.to_datetime(ts_series, errors="coerce")
            if parsed.isna().any():
                ts_issues.append("unparseable_or_missing_timestamps")
            elif not parsed.is_monotonic_increasing:
                ts_issues.append("non_monotonic_timestamps")
        for c in future_name_hits:
            flagged_cols.add(c)
        if future_name_hits or ts_issues:
            checks.append(
                LeakageCheckResult(
                    check_id="future_leakage",
                    name="Future Information & Temporal Ordering",
                    status="fail",
                    severity="critical",
                    required_inputs=["X", "timestamps"],
                    evidence={"future_columns": future_name_hits, "timestamp_issues": ts_issues, "timestamps_supplied": ts_series is not None},
                    plain_language_explanation=(
                        "Detected future-named attributes or out-of-order timestamps, risking reverse-causality leakage from future rows into past predictions."
                    ),
                    remediation="Sort series chronologically by timestamp, drop future/lead columns, and avoid backward-fill imputation.",
                )
            )
        elif ts_series is None and not non_temporal:
            checks.append(
                LeakageCheckResult(
                    check_id="future_leakage",
                    name="Future Information & Temporal Ordering",
                    status="not_evaluated",
                    severity="medium",
                    required_inputs=["timestamps"],
                    missing_inputs=["timestamps"],
                    evidence={"future_columns": [], "timestamps_supplied": False},
                    plain_language_explanation=(
                        "No future-named column patterns were detected, but chronological ordering could not be verified because `timestamps` were not supplied (pass `non_temporal=True` for static snapshots)."
                    ),
                    remediation="Supply explicit `timestamps=...` (or pass `non_temporal=True` if dataset has no time dimension).",
                )
            )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="future_leakage",
                    name="Future Information & Temporal Ordering",
                    status="pass",
                    severity="low",
                    required_inputs=["timestamps"] if not non_temporal else ["X"],
                    evidence={"timestamps_verified": ts_series is not None, "non_temporal": non_temporal},
                    plain_language_explanation=(
                        "Chronological timestamps verified monotonic and no future-named fields detected."
                        if ts_series is not None
                        else "Static non-temporal snapshot verified free of future-named attributes."
                    ),
                )
            )

        # 3. Train/test row overlap
        if X_test is not None:
            df_test = _to_dataframe(X_test)
            h_tr = _row_hashes(df_features)
            h_te = set(_row_hashes(df_test))
            shared = sum(1 for h in h_tr if h in h_te)
            overlap_ratio = shared / max(1, len(h_tr))
            overlap_metrics["train_test_row_overlap"] = round(overlap_ratio, 4)
            if shared > 0:
                checks.append(
                    LeakageCheckResult(
                        check_id="train_test_overlap",
                        name="Train / Test Row Overlap",
                        status="fail",
                        severity="critical",
                        required_inputs=["X", "X_test"],
                        evidence={"overlapping_rows": shared, "overlap_ratio": round(overlap_ratio, 4)},
                        plain_language_explanation=(
                            f"Found {shared} identical rows appearing in both training and test splits ({overlap_ratio:.1%})."
                        ),
                        remediation="Deduplicate rows prior to splitting or partition strictly by entity/time.",
                    )
                )
            else:
                checks.append(
                    LeakageCheckResult(
                        check_id="train_test_overlap",
                        name="Train / Test Row Overlap",
                        status="pass",
                        severity="low",
                        required_inputs=["X", "X_test"],
                        evidence={"overlapping_rows": 0, "overlap_ratio": 0.0},
                        plain_language_explanation="Zero identical rows shared between training and test data.",
                    )
                )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="train_test_overlap",
                    name="Train / Test Row Overlap",
                    status="not_evaluated",
                    severity="medium",
                    required_inputs=["X_test"],
                    missing_inputs=["X_test"],
                    plain_language_explanation="Not evaluated: `X_test` was not supplied, so inter-split row overlap could not be checked.",
                    remediation="Pass holdout/test features via `X_test=` or `test_data=` to verify train/test separation.",
                )
            )

        # 4. Entity / group overlap
        if groups is not None and groups_test is not None:
            g_tr = set(np.asarray(groups).tolist())
            g_te = set(np.asarray(groups_test).tolist())
            shared_g = g_tr & g_te
            grp_ratio = len(shared_g) / max(1, len(g_te))
            overlap_metrics["group_overlap_ratio"] = round(grp_ratio, 4)
            if shared_g:
                checks.append(
                    LeakageCheckResult(
                        check_id="group_overlap",
                        name="Entity / Group Split Overlap",
                        status="fail",
                        severity="high",
                        required_inputs=["groups", "groups_test"],
                        evidence={"shared_groups_count": len(shared_g), "sample_shared_groups": sorted(map(str, list(shared_g)[:5]))},
                        plain_language_explanation=(
                            f"{len(shared_g)} entity/group identifiers appear in both train and test sets, allowing identity memorization."
                        ),
                        remediation="Use GroupKFold or group-aware temporal splits keyed on entity ID.",
                    )
                )
            else:
                checks.append(
                    LeakageCheckResult(
                        check_id="group_overlap",
                        name="Entity / Group Split Overlap",
                        status="pass",
                        severity="low",
                        required_inputs=["groups", "groups_test"],
                        plain_language_explanation="Train and test entities/groups are completely disjoint.",
                    )
                )
        elif independent_entities:
            checks.append(
                LeakageCheckResult(
                    check_id="group_overlap",
                    name="Entity / Group Split Overlap",
                    status="pass",
                    severity="low",
                    required_inputs=["groups", "groups_test"],
                    evidence={"independent_entities_attested": True},
                    plain_language_explanation="Caller explicitly declared observations correspond to independent entities with no grouping key.",
                )
            )
        else:
            missing_grp = [name for name, val in (("groups", groups), ("groups_test", groups_test)) if val is None]
            checks.append(
                LeakageCheckResult(
                    check_id="group_overlap",
                    name="Entity / Group Split Overlap",
                    status="not_evaluated",
                    severity="medium",
                    required_inputs=["groups", "groups_test"],
                    missing_inputs=missing_grp,
                    plain_language_explanation=(
                        "Not evaluated: entity/group partition IDs were not supplied (entity/subject leakage cannot be ruled out)."
                    ),
                    remediation="Supply `groups` and `groups_test` (or set `independent_entities=True` for independent single-row subjects).",
                )
            )

        # 5. Duplicate row inflation check
        if len(df_features) == 0:
            checks.append(
                LeakageCheckResult(
                    check_id="duplicate_rows",
                    name="Duplicate Row Inflation",
                    status="not_evaluated",
                    severity="medium",
                    required_inputs=["X"],
                    missing_inputs=["non_empty_X"],
                    plain_language_explanation="Not evaluated: input dataset contains zero rows.",
                )
            )
        else:
            dup_count = int(df_features.duplicated().sum())
            dup_ratio = dup_count / max(1, len(df_features))
            overlap_metrics["duplicate_row_ratio"] = round(dup_ratio, 4)
            if dup_ratio >= duplicate_fail_threshold:
                checks.append(
                    LeakageCheckResult(
                        check_id="duplicate_rows",
                        name="Duplicate Row Inflation",
                        status="fail",
                        severity="high",
                        required_inputs=["X"],
                        evidence={"duplicate_rows": dup_count, "duplicate_ratio": round(dup_ratio, 4)},
                        plain_language_explanation=(
                            f"{dup_ratio:.1%} of rows ({dup_count}) are exact duplicates, which will leak copies across K-Fold splits."
                        ),
                        remediation="Deduplicate rows or group identical records before splitting.",
                    )
                )
            elif dup_ratio >= duplicate_warn_threshold:
                checks.append(
                    LeakageCheckResult(
                        check_id="duplicate_rows",
                        name="Duplicate Row Inflation",
                        status="warn",
                        severity="medium",
                        required_inputs=["X"],
                        evidence={"duplicate_rows": dup_count, "duplicate_ratio": round(dup_ratio, 4)},
                        plain_language_explanation=(
                            f"{dup_ratio:.1%} duplicate rows detected; review whether repeated measurements belong to repeated entities."
                        ),
                        remediation="Consider deduplication or GroupKFold.",
                    )
                )
            else:
                checks.append(
                    LeakageCheckResult(
                        check_id="duplicate_rows",
                        name="Duplicate Row Inflation",
                        status="pass",
                        severity="low",
                        required_inputs=["X"],
                        evidence={"duplicate_rows": dup_count, "duplicate_ratio": round(dup_ratio, 4)},
                        plain_language_explanation="Duplicate row rate is within safe bounds.",
                    )
                )

        # 6. Global preprocessing before split check [heuristic, inspects nested Pipelines]
        expanded_preprocs = _walk_sklearn_estimators(preprocessors)
        prefit_preprocs = [
            type(p).__name__
            for p in expanded_preprocs
            if any(
                hasattr(p, attr)
                for attr in ("mean_", "scale_", "statistics_", "n_samples_seen_", "data_min_", "categories_", "idf_")
            )
        ]
        global_scaled_suspect = False
        if X_test is not None and not num_df.empty:
            num_te = _to_dataframe(X_test).select_dtypes(include=[np.number])
            if num_te.shape[1] == num_df.shape[1] and len(num_df) >= 10 and len(num_te) >= 10:
                combined = np.vstack([num_df.to_numpy(dtype=float), num_te.to_numpy(dtype=float)])
                if np.isfinite(combined).all():
                    col_means_comb = np.mean(combined, axis=0)
                    col_stds_comb = np.std(combined, axis=0)
                    col_means_tr = np.mean(num_df.to_numpy(dtype=float), axis=0)
                    if (
                        np.all(np.abs(col_means_comb) < 1e-7)
                        and np.all(np.abs(col_stds_comb - 1.0) < 1e-4)
                        and np.any(np.abs(col_means_tr) > 0.05)
                    ):
                        global_scaled_suspect = True

        if prefit_preprocs or global_scaled_suspect:
            checks.append(
                LeakageCheckResult(
                    check_id="global_preprocessing_leakage",
                    name="Pre-Split Global Scaling / Imputation",
                    status="fail",
                    severity="high",
                    is_heuristic=True,
                    required_inputs=["preprocessors", "X_test"],
                    evidence={"prefitted_transformers": prefit_preprocs, "global_standardization_signature": global_scaled_suspect},
                    plain_language_explanation=(
                        "Detected a pre-fitted transformer (including nested Pipeline/ColumnTransformer steps) or full-dataset standardization applied across train and test combined."
                    ),
                    remediation="Fit transformers strictly inside each training fold (e.g., VeriPatternTabularPreprocessor / unfitted sklearn Pipeline).",
                )
            )
        elif preprocessors is not None or X_test is not None:
            checks.append(
                LeakageCheckResult(
                    check_id="global_preprocessing_leakage",
                    name="Pre-Split Global Scaling / Imputation",
                    status="pass",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["preprocessors", "X_test"],
                    evidence={"inspected_transformers": len(expanded_preprocs), "x_test_checked": X_test is not None},
                    plain_language_explanation="No pre-fitted transformers or combined train+test standardization signatures detected.",
                )
            )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="global_preprocessing_leakage",
                    name="Pre-Split Global Scaling / Imputation",
                    status="not_evaluated",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["preprocessors", "X_test"],
                    missing_inputs=["preprocessors", "X_test"],
                    plain_language_explanation="Not evaluated: neither fitted/unfitted `preprocessors` nor `X_test` were provided to inspect pre-split scaling.",
                    remediation="Pass pipeline `preprocessors=` and `X_test=` to audit preprocessing isolation.",
                )
            )

        # 7. Feature selection before split check [heuristic, inspects nested Pipelines]
        expanded_selectors = _walk_sklearn_estimators(feature_selectors)
        prefit_selectors = [
            type(s).__name__
            for s in expanded_selectors
            if any(hasattr(s, attr) for attr in ("support_", "scores_", "pvalues_", "ranking_"))
        ]
        if preselected_on_full_data or prefit_selectors:
            checks.append(
                LeakageCheckResult(
                    check_id="feature_selection_leakage",
                    name="Pre-Split Feature Selection",
                    status="fail",
                    severity="high",
                    is_heuristic=True,
                    required_inputs=["feature_selectors"],
                    evidence={"preselected_on_full_data": preselected_on_full_data, "prefitted_selectors": prefit_selectors},
                    plain_language_explanation="Supervised feature selection was executed or fitted outside cross-validation folds.",
                    remediation="Perform feature selection inside CV folds or via VeriPattern's fold-local discovery loop.",
                )
            )
        elif feature_selectors is not None:
            checks.append(
                LeakageCheckResult(
                    check_id="feature_selection_leakage",
                    name="Pre-Split Feature Selection",
                    status="pass",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["feature_selectors"],
                    evidence={"inspected_selectors": len(expanded_selectors)},
                    plain_language_explanation="Inspected selectors show no pre-split fitted selection state.",
                )
            )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="feature_selection_leakage",
                    name="Pre-Split Feature Selection",
                    status="not_evaluated",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["feature_selectors"],
                    missing_inputs=["feature_selectors"],
                    plain_language_explanation="Not evaluated: no selector objects were supplied, so external pre-filtering before splitting cannot be ruled out.",
                    remediation="Supply pipeline selectors via `feature_selectors=` (pass `[]` if no external selection occurred).",
                )
            )

        # 8. Oversampling / SMOTE leakage across splits check [heuristic, standardized distances up to 1000 sampled rows]
        if X_test is None or num_df.empty:
            checks.append(
                LeakageCheckResult(
                    check_id="oversampling_leakage",
                    name="Cross-Split Synthetic / Cloned Samples",
                    status="not_evaluated",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["X_test"],
                    missing_inputs=["X_test"] if X_test is None else ["numeric_features"],
                    plain_language_explanation="Not evaluated: `X_test` with numeric features is required to check cross-split cloned or oversampled points.",
                    remediation="Provide `X_test` to check nearest-neighbor proximity across splits.",
                )
            )
        else:
            num_te = _to_dataframe(X_test).select_dtypes(include=[np.number])
            if num_te.shape[1] != num_df.shape[1] or len(num_te) == 0:
                checks.append(
                    LeakageCheckResult(
                        check_id="oversampling_leakage",
                        name="Cross-Split Synthetic / Cloned Samples",
                        status="not_evaluated",
                        severity="medium",
                        is_heuristic=True,
                        required_inputs=["X_test"],
                        missing_inputs=["aligned_numeric_X_test"],
                        plain_language_explanation="Not evaluated: `X_test` numeric column count does not match training numeric columns.",
                    )
                )
            else:
                a_full = num_df.to_numpy(dtype=float)
                b_full = num_te.to_numpy(dtype=float)
                a = _sample_rows(a_full, 500)
                b = _sample_rows(b_full, 500)
                col_stds = np.nanstd(a, axis=0)
                col_stds = np.where(col_stds > 1e-12, col_stds, 1.0)
                a_norm = a / col_stds
                b_norm = b / col_stds
                cross_near_dups = 0
                if np.isfinite(a_norm).all() and np.isfinite(b_norm).all():
                    dists = np.linalg.norm(a_norm[:, None, :] - b_norm[None, :, :], axis=2)
                    cross_near_dups = int((dists.min(axis=0) < 1e-7).sum())
                if cross_near_dups > 0:
                    checks.append(
                        LeakageCheckResult(
                            check_id="oversampling_leakage",
                            name="Cross-Split Synthetic / Cloned Samples",
                            status="fail",
                            severity="high",
                            is_heuristic=True,
                            required_inputs=["X", "X_test"],
                            evidence={"cross_split_near_zero_distance": cross_near_dups, "sampled_train": len(a), "sampled_test": len(b)},
                            plain_language_explanation=(
                                f"{cross_near_dups} sampled test points lie within standardized distance 1e-7 of training points, consistent with pre-split oversampling or cloned rows."
                            ),
                            remediation="Apply oversampling/SMOTE exclusively inside the training fold after train/test separation.",
                        )
                    )
                else:
                    checks.append(
                        LeakageCheckResult(
                            check_id="oversampling_leakage",
                            name="Cross-Split Synthetic / Cloned Samples",
                            status="pass",
                            severity="low",
                            is_heuristic=True,
                            required_inputs=["X", "X_test"],
                            evidence={"sampled_train": len(a), "sampled_test": len(b)},
                            plain_language_explanation="No near-identical cloned sample overlap found between sampled train and test splits.",
                        )
                    )

        # 9. Rolling-window temporal overlap under non-chronological CV [heuristic]
        if num_df.empty or num_df.shape[1] < 2 or len(num_df) < 6:
            checks.append(
                LeakageCheckResult(
                    check_id="rolling_window_leakage",
                    name="Overlapping Sliding-Window Split Risk",
                    status="not_evaluated",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["X (numeric >= 2 cols, >= 6 rows)"],
                    missing_inputs=["sufficient_numeric_features"],
                    plain_language_explanation="Not evaluated: too few numeric columns or rows to test shifted rolling-window structure.",
                )
            )
        else:
            rolling_overlap_detected = False
            rolling_name_cols = [str(c) for c in df_features.columns if _ROLLING_COL_PATTERNS.search(str(c))]
            if num_df.shape[1] >= 4:
                arr_raw = num_df.to_numpy(dtype=float)
                if np.isfinite(arr_raw).all() and np.allclose(arr_raw[1:, :-1], arr_raw[:-1, 1:], atol=1e-6):
                    rolling_overlap_detected = True
            non_temporal_cv = cv_strategy not in ("walk_forward", "purged_walk_forward", "sliding_walk_forward")
            if rolling_overlap_detected and non_temporal_cv:
                checks.append(
                    LeakageCheckResult(
                        check_id="rolling_window_leakage",
                        name="Overlapping Sliding-Window Split Risk",
                        status="fail",
                        severity="high",
                        is_heuristic=True,
                        required_inputs=["X", "cv_strategy"],
                        evidence={"shifted_window_match": True, "cv_strategy": cv_strategy},
                        plain_language_explanation=(
                            f"Consecutive rows form an overlapping shifted window while non-chronological CV (`{cv_strategy}`) was requested, leaking adjacent points across train and test."
                        ),
                        remediation="Use `purged_walk_forward` with purge_samples >= window_size or construct non-overlapping windows.",
                    )
                )
            elif rolling_name_cols and non_temporal_cv:
                checks.append(
                    LeakageCheckResult(
                        check_id="rolling_window_leakage",
                        name="Overlapping Sliding-Window Split Risk",
                        status="warn",
                        severity="medium",
                        is_heuristic=True,
                        required_inputs=["X", "cv_strategy"],
                        evidence={"rolling_or_lag_columns": rolling_name_cols, "cv_strategy": cv_strategy},
                        plain_language_explanation=(
                            f"Detected rolling/lag columns ({rolling_name_cols}) alongside non-temporal CV (`{cv_strategy}`); verify observations are truly time-independent."
                        ),
                        remediation="Switch to chronological `walk_forward` or `purged_walk_forward` splitting.",
                    )
                )
            else:
                checks.append(
                    LeakageCheckResult(
                        check_id="rolling_window_leakage",
                        name="Overlapping Sliding-Window Split Risk",
                        status="pass",
                        severity="low",
                        is_heuristic=True,
                        required_inputs=["X", "cv_strategy"],
                        plain_language_explanation="No unpurged overlapping sliding-window row shifts detected for the configured CV strategy.",
                    )
                )

        # 10. Forecast horizon contamination [heuristic]
        if non_temporal and ts_series is None:
            checks.append(
                LeakageCheckResult(
                    check_id="horizon_contamination",
                    name="Forecast Horizon Alignment",
                    status="pass",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["non_temporal"],
                    evidence={"non_temporal": True},
                    plain_language_explanation="Static non-temporal snapshot does not require a multi-step forecast horizon shift.",
                )
            )
        elif ts_series is None or forecast_horizon is None:
            missing_h = [n for n, v in (("timestamps", ts_series), ("forecast_horizon", forecast_horizon)) if v is None]
            checks.append(
                LeakageCheckResult(
                    check_id="horizon_contamination",
                    name="Forecast Horizon Alignment",
                    status="not_evaluated",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["timestamps", "forecast_horizon"],
                    missing_inputs=missing_h,
                    plain_language_explanation=(
                        f"Not evaluated: missing {', '.join(missing_h)} so forward target horizon alignment could not be verified."
                    ),
                    remediation="Provide `timestamps` and explicit `forecast_horizon >= 1` for time-series forecasting workflows.",
                )
            )
        elif forecast_horizon <= 0:
            checks.append(
                LeakageCheckResult(
                    check_id="horizon_contamination",
                    name="Forecast Horizon Alignment",
                    status="warn",
                    severity="medium",
                    is_heuristic=True,
                    required_inputs=["timestamps", "forecast_horizon"],
                    evidence={"forecast_horizon": forecast_horizon},
                    plain_language_explanation=(
                        "Temporal dataset evaluated with forecast_horizon <= 0; verify contemporaneous features are observable at prediction time."
                    ),
                    remediation="Set forecast_horizon >= 1 to align features at time t with targets at t + horizon.",
                )
            )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="horizon_contamination",
                    name="Forecast Horizon Alignment",
                    status="pass",
                    severity="low",
                    is_heuristic=True,
                    required_inputs=["timestamps", "forecast_horizon"],
                    evidence={"forecast_horizon": forecast_horizon},
                    plain_language_explanation=(
                        f"Configured forecast_horizon={forecast_horizon} (>= 1); causal feature-to-future-target alignment requested (note: verify target engineering did not use future aggregates)."
                    ),
                )
            )

        n_fail = sum(1 for c in checks if c.status == "fail")
        n_warn = sum(1 for c in checks if c.status == "warn")
        n_pass = sum(1 for c in checks if c.status == "pass")
        n_not_eval = sum(1 for c in checks if c.status == "not_evaluated")
        n_eval = len(checks) - n_not_eval
        cov_pct = round(100.0 * n_eval / max(1, len(checks)), 1)
        all_missing = sorted({m for c in checks for m in c.missing_inputs})
        heuristics = [c.check_id for c in checks if c.is_heuristic]

        if n_fail > 0:
            assessment: Literal["NO_KNOWN_ISSUES", "ISSUES_FOUND", "INSUFFICIENT_EVIDENCE"] = "ISSUES_FOUND"
        elif n_not_eval > 0:
            assessment = "INSUFFICIENT_EVIDENCE"
        else:
            assessment = "NO_KNOWN_ISSUES"

        if any(c.status == "fail" and c.severity == "critical" for c in checks):
            risk: Literal["low", "medium", "high", "critical", "unknown"] = "critical"
        elif n_fail > 0:
            risk = "high"
        elif n_warn > 0:
            risk = "medium"
        elif n_not_eval > 0:
            risk = "unknown"
        else:
            risk = "low"

        passed = assessment == "NO_KNOWN_ISSUES"
        summary = (
            f"Leakage audit {assessment} (risk={risk}, evaluated {n_eval}/{len(checks)} checks = {cov_pct:.0f}% coverage): "
            f"{n_pass} passed, {n_warn} warnings, {n_fail} failures, {n_not_eval} not_evaluated."
        )
        return LeakageAuditReport(
            passed=passed,
            has_failures=n_fail > 0,
            overall_assessment=assessment,
            risk_level=risk,
            checks_evaluated=n_eval,
            checks_not_evaluated=n_not_eval,
            evidence_coverage_pct=cov_pct,
            missing_inputs=all_missing,
            heuristic_checks=heuristics,
            checks=checks,
            flagged_columns=sorted(flagged_cols),
            overlap_metrics=overlap_metrics,
            summary=summary,
        )


def audit_leakage(X: Any, y: Any | None = None, **kwargs: Any) -> LeakageAuditReport:
    """Convenience function running all 10 VeriPattern leakage diagnostics."""
    return LeakageAuditor().audit(X, y, **kwargs)
