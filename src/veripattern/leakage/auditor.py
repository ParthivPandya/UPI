"""Comprehensive 10-check ML data & evaluation leakage auditor for tabular and time-series datasets."""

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


class LeakageCheckResult(BaseModel):
    """Outcome for one individual leakage diagnostic check."""

    check_id: str
    name: str
    status: Literal["pass", "warn", "fail"]
    severity: Literal["low", "medium", "high", "critical"]
    evidence: dict[str, Any] = Field(default_factory=dict)
    plain_language_explanation: str
    remediation: str = ""


class LeakageAuditReport(BaseModel):
    """Structured audit summarizing all 10 ML leakage checks."""

    passed: bool
    risk_level: Literal["low", "medium", "high", "critical"]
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
        norm = tuple(round(float(v), 6) if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(float(v)) else str(v) for v in row)
        hashes.append(hashlib.sha256(repr(norm).encode("utf-8")).hexdigest())
    return hashes


class LeakageAuditor:
    """
    Runs 10 deterministic leakage diagnostics before model training or validation:
      1. Target leakage (proxy columns / extreme correlation)
      2. Future information / reverse causality (names & timestamp ordering)
      3. Train/test row overlap
      4. Entity / group overlap across splits
      5. Duplicate / near-duplicate row inflation
      6. Global preprocessing before split
      7. Feature selection before split
      8. Oversampling / SMOTE synthetic neighbor leakage across splits
      9. Rolling-window temporal overlap under non-chronological CV
     10. Forecast horizon contamination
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
        target_corr_threshold: float = 0.985,
        duplicate_warn_threshold: float = 0.05,
        duplicate_fail_threshold: float = 0.25,
    ) -> LeakageAuditReport:
        df = _to_dataframe(X)
        flagged_cols: set[str] = set()
        checks: list[LeakageCheckResult] = []
        overlap_metrics: dict[str, float] = {}

        # Extract timestamp vector if embedded in DataFrame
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

        # 1. Target leakage check
        suspicious_target_cols: list[str] = []
        extreme_corr_cols: list[dict[str, Any]] = []
        for col in df_features.columns:
            if _TARGET_NAME_PATTERNS.search(str(col)):
                suspicious_target_cols.append(str(col))
                flagged_cols.add(str(col))

        if y is not None and not num_df.empty:
            y_arr = np.asarray(y, dtype=float).ravel() if np.issubdtype(np.asarray(y).dtype, np.number) else pd.factorize(y)[0].astype(float)
            if len(y_arr) == len(num_df) and np.std(y_arr) > 1e-12:
                for col in num_df.columns:
                    vals = num_df[col].to_numpy(dtype=float)
                    mask = np.isfinite(vals) & np.isfinite(y_arr)
                    if mask.sum() >= 5 and np.std(vals[mask]) > 1e-12 and np.std(y_arr[mask]) > 1e-12:
                        corr = float(abs(np.corrcoef(vals[mask], y_arr[mask])[0, 1]))
                        if np.isfinite(corr) and corr >= target_corr_threshold:
                            extreme_corr_cols.append({"column": str(col), "abs_corr": round(corr, 5)})
                            flagged_cols.add(str(col))

        if suspicious_target_cols or extreme_corr_cols:
            checks.append(
                LeakageCheckResult(
                    check_id="target_leakage",
                    name="Target / Proxy Column Leakage",
                    status="fail",
                    severity="critical",
                    evidence={"name_hits": suspicious_target_cols, "extreme_correlations": extreme_corr_cols},
                    plain_language_explanation=(
                        f"Detected probable target proxy columns ({suspicious_target_cols or [c['column'] for c in extreme_corr_cols]}). "
                        "A feature nearly identical to the outcome will inflate validation metrics unrealistically."
                    ),
                    remediation="Remove post-outcome targets/proxies and exclude post-event columns before splitting.",
                )
            )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="target_leakage",
                    name="Target / Proxy Column Leakage",
                    status="pass",
                    severity="low",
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
                    evidence={"future_columns": future_name_hits, "timestamp_issues": ts_issues},
                    plain_language_explanation=(
                        "Detected future-named attributes or out-of-order timestamps, risking reverse-causality leakage from future rows into past predictions."
                    ),
                    remediation="Sort series chronologically by timestamp, drop future/lead columns, and avoid backward-fill imputation.",
                )
            )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="future_leakage",
                    name="Future Information & Temporal Ordering",
                    status="pass",
                    severity="low",
                    plain_language_explanation="No future-named fields or chronological ordering violations detected.",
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
                        evidence={"overlapping_rows": 0, "overlap_ratio": 0.0},
                        plain_language_explanation="Zero identical rows shared between training and test data.",
                    )
                )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="train_test_overlap",
                    name="Train / Test Row Overlap",
                    status="pass",
                    severity="low",
                    plain_language_explanation="Single dataset check passed; pass X_test to verify inter-split row overlap.",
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
                        plain_language_explanation="Train and test entities/groups are completely disjoint.",
                    )
                )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="group_overlap",
                    name="Entity / Group Split Overlap",
                    status="pass",
                    severity="low",
                    plain_language_explanation="No overlapping group partition metadata provided (pass `groups` & `groups_test` if applicable).",
                )
            )

        # 5. Duplicate row inflation check
        dup_count = int(df_features.duplicated().sum()) if len(df_features) > 0 else 0
        dup_ratio = dup_count / max(1, len(df_features))
        overlap_metrics["duplicate_row_ratio"] = round(dup_ratio, 4)
        if dup_ratio >= duplicate_fail_threshold:
            checks.append(
                LeakageCheckResult(
                    check_id="duplicate_rows",
                    name="Duplicate Row Inflation",
                    status="fail",
                    severity="high",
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
                    evidence={"duplicate_rows": dup_count, "duplicate_ratio": round(dup_ratio, 4)},
                    plain_language_explanation="Duplicate row rate is within safe bounds.",
                )
            )

        # 6. Global preprocessing before split check
        prefit_preprocs = [
            type(p).__name__
            for p in (preprocessors or [])
            if any(hasattr(p, attr) for attr in ("mean_", "scale_", "statistics_", "n_samples_seen_", "data_min_"))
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
                    if np.all(np.abs(col_means_comb) < 1e-7) and np.all(np.abs(col_stds_comb - 1.0) < 1e-4) and np.any(np.abs(col_means_tr) > 0.05):
                        global_scaled_suspect = True

        if prefit_preprocs or global_scaled_suspect:
            checks.append(
                LeakageCheckResult(
                    check_id="global_preprocessing_leakage",
                    name="Pre-Split Global Scaling / Imputation",
                    status="fail",
                    severity="high",
                    evidence={"prefitted_transformers": prefit_preprocs, "global_standardization_signature": global_scaled_suspect},
                    plain_language_explanation=(
                        "Detected a pre-fitted transformer or full-dataset standardization applied across train and test combined."
                    ),
                    remediation="Fit StandardScaler / SimpleImputer strictly inside each training fold (e.g., UPITabularPreprocessor / VeriPatternTabularPreprocessor).",
                )
            )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="global_preprocessing_leakage",
                    name="Pre-Split Global Scaling / Imputation",
                    status="pass",
                    severity="low",
                    plain_language_explanation="No pre-fitted global scalers or combined train+test scaling signatures detected.",
                )
            )

        # 7. Feature selection before split check
        prefit_selectors = [
            type(s).__name__
            for s in (feature_selectors or [])
            if any(hasattr(s, attr) for attr in ("support_", "scores_", "pvalues_", "ranking_"))
        ]
        if preselected_on_full_data or prefit_selectors:
            checks.append(
                LeakageCheckResult(
                    check_id="feature_selection_leakage",
                    name="Pre-Split Feature Selection",
                    status="fail",
                    severity="high",
                    evidence={"preselected_on_full_data": preselected_on_full_data, "prefitted_selectors": prefit_selectors},
                    plain_language_explanation="Supervised feature selection was executed or fitted outside cross-validation folds.",
                    remediation="Perform feature selection inside CV folds or via VeriPattern's fold-isolated pipeline.",
                )
            )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="feature_selection_leakage",
                    name="Pre-Split Feature Selection",
                    status="pass",
                    severity="low",
                    plain_language_explanation="No pre-split supervised feature selector state detected.",
                )
            )

        # 8. Oversampling / SMOTE leakage across splits check
        cross_near_dups = 0
        if X_test is not None and not num_df.empty:
            num_te = _to_dataframe(X_test).select_dtypes(include=[np.number])
            if num_te.shape[1] == num_df.shape[1] and len(num_df) > 0 and len(num_te) > 0:
                a = num_df.to_numpy(dtype=float)[:250]
                b = num_te.to_numpy(dtype=float)[:250]
                if np.isfinite(a).all() and np.isfinite(b).all():
                    dists = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
                    cross_near_dups = int((dists.min(axis=0) < 1e-8).sum())
        if cross_near_dups > 0:
            checks.append(
                LeakageCheckResult(
                    check_id="oversampling_leakage",
                    name="Cross-Split Synthetic / Cloned Samples",
                    status="fail",
                    severity="high",
                    evidence={"cross_split_near_zero_distance": cross_near_dups},
                    plain_language_explanation=(
                        f"{cross_near_dups} test samples lie within numerical epsilon (1e-8) of training samples, consistent with pre-split oversampling/SMOTE or duplicated records."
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
                    plain_language_explanation="No near-identical synthetic or cloned sample overlap found between splits.",
                )
            )

        # 9. Rolling-window temporal overlap under non-chronological CV
        rolling_overlap_detected = False
        if not num_df.empty and num_df.shape[1] >= 4 and len(num_df) >= 6:
            arr_raw = num_df.to_numpy(dtype=float)
            if np.isfinite(arr_raw).all() and np.allclose(arr_raw[1:, :-1], arr_raw[:-1, 1:], atol=1e-6):
                rolling_overlap_detected = True
        if rolling_overlap_detected and cv_strategy not in ("walk_forward", "purged_walk_forward", "sliding_walk_forward"):
            checks.append(
                LeakageCheckResult(
                    check_id="rolling_window_leakage",
                    name="Overlapping Sliding-Window Split Risk",
                    status="fail",
                    severity="high",
                    evidence={"shifted_window_match": True, "cv_strategy": cv_strategy},
                    plain_language_explanation=(
                        "Consecutive rows appear shifted from an overlapping sliding window while non-chronological CV (`"
                        f"{cv_strategy}`) was requested, which will leak adjacent window points across train and test."
                    ),
                    remediation="Use `purged_walk_forward` with purge_samples >= window_size or step rows non-overlapping.",
                )
            )
        else:
            checks.append(
                LeakageCheckResult(
                    check_id="rolling_window_leakage",
                    name="Overlapping Sliding-Window Split Risk",
                    status="pass",
                    severity="low",
                    plain_language_explanation="No unpurged overlapping sliding-window row shifts found for the selected CV strategy.",
                )
            )

        # 10. Forecast horizon contamination
        if ts_series is not None and forecast_horizon is not None and forecast_horizon <= 0:
            checks.append(
                LeakageCheckResult(
                    check_id="horizon_contamination",
                    name="Forecast Horizon Alignment",
                    status="warn",
                    severity="medium",
                    evidence={"forecast_horizon": forecast_horizon},
                    plain_language_explanation=(
                        "Temporal dataset evaluated with forecast_horizon <= 0; verify contemporaneous features are actually observable at prediction time."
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
                    plain_language_explanation="Forecast horizon configuration shows no obvious contemporaneous target alignment conflict.",
                )
            )

        n_fail = sum(1 for c in checks if c.status == "fail")
        n_warn = sum(1 for c in checks if c.status == "warn")
        if any(c.status == "fail" and c.severity == "critical" for c in checks):
            risk: Literal["low", "medium", "high", "critical"] = "critical"
        elif n_fail > 0:
            risk = "high"
        elif n_warn > 0:
            risk = "medium"
        else:
            risk = "low"

        passed = n_fail == 0
        summary = (
            f"Leakage audit {'PASSED' if passed else 'FAILED'} (risk={risk}): "
            f"{10 - n_fail - n_warn}/10 passed, {n_warn} warnings, {n_fail} failures."
        )
        return LeakageAuditReport(
            passed=passed,
            risk_level=risk,
            checks=checks,
            flagged_columns=sorted(flagged_cols),
            overlap_metrics=overlap_metrics,
            summary=summary,
        )


def audit_leakage(X: Any, y: Any | None = None, **kwargs: Any) -> LeakageAuditReport:
    """Convenience function running all 10 VeriPattern leakage diagnostics."""
    return LeakageAuditor().audit(X, y, **kwargs)
