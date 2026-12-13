"""Controlled cross-domain transferability assessment, fold-isolated feature fitting, time-series splits, and statistical verdict gating."""

from __future__ import annotations

import copy
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from upi.core.models import PatternDefinition
from upi.ingestion.engine import DatasetBundle


class CompatibilityReport(BaseModel):
    """Pre-transfer structural, domain, and context compatibility check."""

    source_pattern_id: str
    target_domain: str
    target_modality: str
    domain_compatible: bool
    modality_compatible: bool
    structural_overlap_score: float
    warnings: list[str] = Field(default_factory=list)


class TransferExperimentReport(BaseModel):
    """Controlled experiment comparing target-domain baseline vs. pattern-assisted learning."""

    source_pattern_id: str
    target_domain: str
    task_type: str  # classification | regression
    metric_name: str
    cv_strategy: str = "stratified"
    fold_isolation_enforced: bool = True
    baseline_mean: float
    baseline_std: float
    pattern_assisted_mean: float
    pattern_assisted_std: float
    performance_delta: float
    delta_ci_lower: float | None = None
    delta_ci_upper: float | None = None
    p_value: float
    significance_test: str = "nadeau_bengio_corrected_t"
    extra_metrics: dict[str, float] = Field(default_factory=dict)
    verdict: str  # positive_transfer | negative_transfer | neutral | inconclusive
    negative_transfer_detected: bool
    explanation: str
    limitations: list[str] = Field(default_factory=list)
    reproducibility_seed: int = 42


class TransferabilityEngine:
    """
    Evaluates whether patterns discovered in one domain help another domain using:
      - Fold-isolated feature fitting (prevents train/test contamination)
      - Stratified, Group, Walk-Forward (TimeSeriesSplit), and Purged/Embargoed CV
      - Configurable metrics (accuracy, balanced_accuracy, f1, roc_auc, pr_auc, r2, mae, rmse)
      - Nadeau-Bengio corrected t-test + 95% CI + 4-state verdict (positive/negative/neutral/inconclusive)
    """

    def assess_compatibility(
        self, pattern: PatternDefinition, target_dataset: DatasetBundle
    ) -> CompatibilityReport:
        domain_compat = pattern.context.domain == target_dataset.domain
        mod_compat = pattern.context.modality == target_dataset.modality
        warnings: list[str] = []

        overlap = 0.0
        if isinstance(target_dataset.data, pd.DataFrame) and pattern.structure.attributes:
            cols = set(map(str, target_dataset.data.columns))
            attrs = set(pattern.structure.attributes)
            overlap = len(cols & attrs) / max(1, len(attrs))
        elif isinstance(target_dataset.data, np.ndarray) and pattern.representations.temporal:
            shape = pattern.representations.temporal.get("shape_vector", [])
            overlap = 1.0 if len(target_dataset.data) >= len(shape) else 0.0
        elif isinstance(target_dataset.data, list) and pattern.structure.sequences:
            vocab = {tok for seq in target_dataset.data if isinstance(seq, list) for tok in seq}
            pat_toks = set(pattern.structure.events)
            overlap = len(vocab & pat_toks) / max(1, len(pat_toks))

        if not domain_compat:
            warnings.append(f"Cross-domain transfer: '{pattern.context.domain}' -> '{target_dataset.domain}'.")
        if not mod_compat:
            warnings.append(f"Cross-modality transfer: '{pattern.context.modality.value}' -> '{target_dataset.modality.value}'.")
        if overlap < 0.5:
            warnings.append(f"Low structural overlap ({overlap:.2f}); high risk of negative transfer.")

        return CompatibilityReport(
            source_pattern_id=pattern.pattern_id,
            target_domain=target_dataset.domain,
            target_modality=target_dataset.modality.value,
            domain_compatible=domain_compat,
            modality_compatible=mod_compat,
            structural_overlap_score=round(overlap, 4),
            warnings=warnings,
        )

    @staticmethod
    def _validate_inputs(
        X: np.ndarray,
        y: np.ndarray,
        is_clf: bool,
        groups: np.ndarray | None,
        n_splits: int,
    ) -> None:
        if X.ndim != 2:
            raise ValueError(f"X_target must be 2D array (got shape {X.shape}).")
        if len(X) != len(y):
            raise ValueError(f"X_target ({len(X)}) and y_target ({len(y)}) must have identical length.")
        if len(X) < 6:
            raise ValueError(f"Transfer evaluation requires at least 6 samples (got {len(X)}).")
        if not np.isfinite(X).all():
            raise ValueError("X_target contains NaN or infinite values.")
        if not np.isfinite(np.asarray(y, dtype=float)).all():
            raise ValueError("y_target contains NaN or infinite values.")
        if groups is not None:
            if len(groups) != len(y):
                raise ValueError("groups must match length of y_target.")
            if len(np.unique(groups)) < 2:
                raise ValueError("groups must contain at least 2 distinct groups.")
        if is_clf:
            classes, counts = np.unique(y, return_counts=True)
            if len(classes) < 2:
                raise ValueError("Classification transfer evaluation requires at least 2 classes in y_target.")
            if np.min(counts) < 2 and n_splits >= 2:
                raise ValueError("Each class must have at least 2 samples for CV evaluation.")

    @staticmethod
    def _build_splits(
        X: np.ndarray,
        y: np.ndarray,
        *,
        is_clf: bool,
        groups: np.ndarray | None,
        cv_strategy: str,
        n_splits: int,
        purge_samples: int,
        embargo_samples: int,
        seed: int,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
        k_folds = min(n_splits, max(2, len(y) // 4))
        strategy = cv_strategy
        if strategy == "auto":
            if groups is not None:
                strategy = "group"
            elif is_clf:
                strategy = "stratified"
            else:
                strategy = "kfold"

        splits: list[tuple[np.ndarray, np.ndarray]] = []
        if strategy in ("walk_forward", "purged_walk_forward"):
            ts_cv = TimeSeriesSplit(n_splits=min(k_folds, max(2, len(y) - 2)))
            gap = purge_samples if strategy == "purged_walk_forward" or purge_samples > 0 else 0
            emb = embargo_samples if strategy == "purged_walk_forward" or embargo_samples > 0 else 0
            for tr, te in ts_cv.split(X):
                if gap > 0:
                    cutoff = int(te[0]) - gap
                    tr = tr[tr < cutoff]
                if emb > 0 and len(tr) > emb + 2:
                    tr = tr[:-emb]
                if groups is not None and len(tr) > 0:
                    test_groups = set(groups[te].tolist())
                    mask = np.asarray([g not in test_groups for g in groups[tr]], dtype=bool)
                    tr = tr[mask]
                if len(tr) >= 2 and len(te) >= 1 and (not is_clf or len(np.unique(y[tr])) >= 2):
                    splits.append((tr, te))
        elif strategy == "group":
            if groups is None:
                raise ValueError("cv_strategy='group' requires non-None groups array.")
            g_cv = GroupKFold(n_splits=min(k_folds, len(np.unique(groups))))
            splits = [(tr, te) for tr, te in g_cv.split(X, y, groups=groups)]
        elif strategy == "stratified":
            _, counts = np.unique(y, return_counts=True)
            sk_folds = max(2, min(k_folds, int(np.min(counts))))
            s_cv = StratifiedKFold(n_splits=sk_folds, shuffle=True, random_state=seed)
            splits = [(tr, te) for tr, te in s_cv.split(X, y)]
        else:
            k_cv = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
            splits = [(tr, te) for tr, te in k_cv.split(X)]

        if not splits:
            raise ValueError(f"CV strategy '{strategy}' produced 0 valid splits after purging/embargo.")
        return splits, strategy

    @staticmethod
    def _compute_fold_feature(
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_te: np.ndarray,
        pattern: PatternDefinition,
        pattern_feature_fn: Any,
        pattern_feature_transformer: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute pattern features STRICTLY inside each fold to prevent cross-fold leakage."""
        if pattern_feature_transformer is not None:
            try:
                tr = clone(pattern_feature_transformer)
            except (TypeError, AttributeError):
                tr = copy.deepcopy(pattern_feature_transformer)
            f_tr = np.asarray(tr.fit_transform(X_tr, y_tr), dtype=float).reshape(len(X_tr), -1)
            f_te = np.asarray(tr.transform(X_te), dtype=float).reshape(len(X_te), -1)
            return f_tr, f_te

        if pattern_feature_fn is not None:
            if hasattr(pattern_feature_fn, "fit") and hasattr(pattern_feature_fn, "transform"):
                try:
                    tr = clone(pattern_feature_fn)
                except (TypeError, AttributeError):
                    tr = copy.deepcopy(pattern_feature_fn)
                tr.fit(X_tr, y_tr)
                f_tr = np.asarray(tr.transform(X_tr), dtype=float).reshape(len(X_tr), -1)
                f_te = np.asarray(tr.transform(X_te), dtype=float).reshape(len(X_te), -1)
                return f_tr, f_te
            f_tr = np.asarray(pattern_feature_fn(X_tr, pattern), dtype=float).reshape(len(X_tr), -1)
            f_te = np.asarray(pattern_feature_fn(X_te, pattern), dtype=float).reshape(len(X_te), -1)
            return f_tr, f_te

        f_tr = TransferabilityEngine._default_pattern_feature(X_tr, pattern)
        f_te = TransferabilityEngine._default_pattern_feature(X_te, pattern)
        return f_tr, f_te

    @staticmethod
    def _score_predictions(
        metric_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray | None,
        is_clf: bool,
    ) -> float:
        if is_clf:
            binary = len(np.unique(y_true)) == 2
            if metric_name == "balanced_accuracy":
                return float(balanced_accuracy_score(y_true, y_pred))
            if metric_name == "f1":
                return float(f1_score(y_true, y_pred, average="binary" if binary else "macro", zero_division=0))
            if metric_name == "pr_auc" and y_prob is not None and binary:
                return float(average_precision_score(y_true, y_prob[:, 1]))
            if metric_name == "roc_auc" and y_prob is not None:
                if binary:
                    return float(roc_auc_score(y_true, y_prob[:, 1]))
                return float(roc_auc_score(y_true, y_prob, multi_class="ovr"))
            return float(accuracy_score(y_true, y_pred))

        if metric_name == "mae":
            return float(mean_absolute_error(y_true, y_pred))
        if metric_name == "rmse":
            return float(root_mean_squared_error(y_true, y_pred))
        return float(r2_score(y_true, y_pred))

    def evaluate_transfer(
        self,
        pattern: PatternDefinition,
        X_target: np.ndarray,
        y_target: np.ndarray,
        *,
        target_domain: str = "target",
        task_type: Literal["auto", "classification", "regression"] = "auto",
        cv_strategy: Literal[
            "auto", "stratified", "kfold", "group", "walk_forward", "purged_walk_forward"
        ] = "auto",
        eval_metric: str = "auto",
        feature_indices: list[int] | None = None,
        groups: np.ndarray | None = None,
        pattern_feature_fn: Any = None,
        pattern_feature_transformer: Any = None,
        n_splits: int = 5,
        purge_samples: int = 0,
        embargo_samples: int = 0,
        alpha: float = 0.05,
        min_effect_margin: float = 0.01,
        equivalence_margin: float = 0.02,
        seed: int = 42,
    ) -> TransferExperimentReport:
        """Run a fold-isolated transfer experiment and classify verdict only with statistical backing."""
        X = np.asarray(X_target, dtype=float)
        y = np.asarray(y_target)
        limitations: list[str] = []

        if task_type == "classification":
            is_clf = True
        elif task_type == "regression":
            is_clf = False
        else:
            unique_y = np.unique(y)
            is_clf = len(unique_y) <= 10 and np.all(np.equal(np.mod(unique_y, 1), 0))
            limitations.append("task_type='auto' inferred; pass explicit task_type for integer-valued regression.")

        self._validate_inputs(X, y, is_clf, groups, n_splits)

        metric_name = ("accuracy" if is_clf else "r2") if eval_metric == "auto" else eval_metric
        lower_is_better = metric_name in ("mae", "rmse", "brier")

        splits, used_strategy = self._build_splits(
            X,
            y,
            is_clf=is_clf,
            groups=groups,
            cv_strategy=cv_strategy,
            n_splits=n_splits,
            purge_samples=purge_samples,
            embargo_samples=embargo_samples,
            seed=seed,
        )

        base_scores: list[float] = []
        aug_scores: list[float] = []
        bal_base: list[float] = []
        bal_aug: list[float] = []
        pr_aucs_base: list[float] = []
        pr_aucs_aug: list[float] = []
        briers_base: list[float] = []
        briers_aug: list[float] = []
        mae_base: list[float] = []
        mae_aug: list[float] = []
        rmse_base: list[float] = []
        rmse_aug: list[float] = []
        train_test_ratios: list[float] = []

        binary_clf = is_clf and len(np.unique(y)) == 2
        X_mapped = X[:, feature_indices] if feature_indices else X

        for train_idx, test_idx in splits:
            train_test_ratios.append(len(test_idx) / max(1, len(train_idx)))

            f_tr, f_te = self._compute_fold_feature(
                X_mapped[train_idx],
                y[train_idx],
                X_mapped[test_idx],
                pattern,
                pattern_feature_fn,
                pattern_feature_transformer,
            )

            Xa_tr_raw = np.hstack([X[train_idx], f_tr])
            Xa_te_raw = np.hstack([X[test_idx], f_te])

            scaler_b = StandardScaler()
            Xb_tr = scaler_b.fit_transform(X[train_idx])
            Xb_te = scaler_b.transform(X[test_idx])

            scaler_a = StandardScaler()
            Xa_tr = scaler_a.fit_transform(Xa_tr_raw)
            Xa_te = scaler_a.transform(Xa_te_raw)

            if is_clf:
                mb = LogisticRegression(max_iter=500, random_state=seed)
                ma = LogisticRegression(max_iter=500, random_state=seed)
            else:
                mb = Ridge(alpha=1.0)
                ma = Ridge(alpha=1.0)

            mb.fit(Xb_tr, y[train_idx])
            ma.fit(Xa_tr, y[train_idx])
            pred_b = mb.predict(Xb_te)
            pred_a = ma.predict(Xa_te)
            prob_b = mb.predict_proba(Xb_te) if is_clf else None
            prob_a = ma.predict_proba(Xa_te) if is_clf else None

            base_scores.append(self._score_predictions(metric_name, y[test_idx], pred_b, prob_b, is_clf))
            aug_scores.append(self._score_predictions(metric_name, y[test_idx], pred_a, prob_a, is_clf))

            if is_clf:
                bal_base.append(float(balanced_accuracy_score(y[test_idx], pred_b)))
                bal_aug.append(float(balanced_accuracy_score(y[test_idx], pred_a)))
                if binary_clf and prob_b is not None and prob_a is not None and len(np.unique(y[test_idx])) == 2:
                    pr_aucs_base.append(float(average_precision_score(y[test_idx], prob_b[:, 1])))
                    pr_aucs_aug.append(float(average_precision_score(y[test_idx], prob_a[:, 1])))
                    briers_base.append(float(brier_score_loss(y[test_idx], prob_b[:, 1])))
                    briers_aug.append(float(brier_score_loss(y[test_idx], prob_a[:, 1])))
            else:
                mae_base.append(float(mean_absolute_error(y[test_idx], pred_b)))
                mae_aug.append(float(mean_absolute_error(y[test_idx], pred_a)))
                rmse_base.append(float(root_mean_squared_error(y[test_idx], pred_b)))
                rmse_aug.append(float(root_mean_squared_error(y[test_idx], pred_a)))

        b_mean = float(np.mean(base_scores))
        b_std = float(np.std(base_scores))
        a_mean = float(np.mean(aug_scores))
        a_std = float(np.std(aug_scores))

        # Improvement delta > 0 ALWAYS means pattern-assisted beat baseline
        diffs = (
            np.asarray(base_scores) - np.asarray(aug_scores)
            if lower_is_better
            else np.asarray(aug_scores) - np.asarray(base_scores)
        )
        delta = float(np.mean(diffs))

        k = len(diffs)
        ci_lo: float | None = None
        ci_hi: float | None = None
        if k >= 2 and float(np.var(diffs, ddof=1)) > 1e-12:
            ratio = float(np.mean(train_test_ratios))
            var_corr = (1.0 / k + ratio) * float(np.var(diffs, ddof=1))
            se_corr = float(np.sqrt(var_corr))
            t_stat = delta / max(1e-12, se_corr)
            p_val = float(2.0 * stats.t.sf(abs(t_stat), df=k - 1))
            t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=k - 1))
            ci_lo = round(delta - t_crit * se_corr, 4)
            ci_hi = round(delta + t_crit * se_corr, 4)
        else:
            pos_folds = int(np.sum(diffs > 0))
            neg_folds = int(np.sum(diffs < 0))
            if k >= 2 and (pos_folds == k or neg_folds == k) and abs(delta) >= min_effect_margin:
                p_val = float(stats.binomtest(max(pos_folds, neg_folds), k, p=0.5, alternative="two-sided").pvalue)
                ci_lo = round(delta, 4)
                ci_hi = round(delta, 4)
            else:
                p_val = 1.0
                ci_lo = round(delta, 4)
                ci_hi = round(delta, 4)

        extra: dict[str, float] = {}
        if is_clf and bal_base:
            extra["baseline_balanced_accuracy"] = round(float(np.mean(bal_base)), 4)
            extra["assisted_balanced_accuracy"] = round(float(np.mean(bal_aug)), 4)
        if pr_aucs_base:
            extra["baseline_pr_auc"] = round(float(np.mean(pr_aucs_base)), 4)
            extra["assisted_pr_auc"] = round(float(np.mean(pr_aucs_aug)), 4)
            extra["baseline_brier"] = round(float(np.mean(briers_base)), 4)
            extra["assisted_brier"] = round(float(np.mean(briers_aug)), 4)
        if mae_base:
            extra["baseline_mae"] = round(float(np.mean(mae_base)), 4)
            extra["assisted_mae"] = round(float(np.mean(mae_aug)), 4)
            extra["baseline_rmse"] = round(float(np.mean(rmse_base)), 4)
            extra["assisted_rmse"] = round(float(np.mean(rmse_aug)), 4)

        stat_sig = p_val <= alpha
        ci_positive = ci_lo is not None and ci_lo > 0.0
        ci_negative = ci_hi is not None and ci_hi < 0.0
        within_eq = ci_lo is not None and ci_hi is not None and ci_lo >= -equivalence_margin and ci_hi <= equivalence_margin

        if delta >= min_effect_margin and stat_sig and ci_positive:
            verdict = "positive_transfer"
            neg = False
            expl = (
                f"Positive transfer established: {metric_name} improved by {delta:+.4f} "
                f"({b_mean:.4f} -> {a_mean:.4f}, 95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}], p={p_val:.4f})."
            )
        elif delta <= -min_effect_margin and stat_sig and ci_negative:
            verdict = "negative_transfer"
            neg = True
            expl = (
                f"Negative transfer established: performance worsened by {delta:+.4f} "
                f"({b_mean:.4f} -> {a_mean:.4f}, 95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}], p={p_val:.4f}). "
                f"Do NOT apply this pattern to '{target_domain}'."
            )
        elif within_eq and abs(delta) < min_effect_margin:
            verdict = "neutral"
            neg = False
            expl = (
                f"Neutral transfer: delta={delta:+.4f} (95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]) lies within "
                f"equivalence margin +/-{equivalence_margin:.2f}."
            )
        else:
            verdict = "inconclusive"
            neg = False
            expl = (
                f"Inconclusive transfer: observed delta={delta:+.4f} ({b_mean:.4f} -> {a_mean:.4f}, "
                f"CI [{ci_lo:+.4f}, {ci_hi:+.4f}], p={p_val:.4f}) lacks statistical confidence "
                f"at alpha={alpha} to classify benefit or harm."
            )

        return TransferExperimentReport(
            source_pattern_id=pattern.pattern_id,
            target_domain=target_domain,
            task_type="classification" if is_clf else "regression",
            metric_name=metric_name,
            cv_strategy=used_strategy,
            fold_isolation_enforced=True,
            baseline_mean=round(b_mean, 4),
            baseline_std=round(b_std, 4),
            pattern_assisted_mean=round(a_mean, 4),
            pattern_assisted_std=round(a_std, 4),
            performance_delta=round(delta, 4),
            delta_ci_lower=ci_lo,
            delta_ci_upper=ci_hi,
            p_value=round(p_val, 6),
            extra_metrics=extra,
            verdict=verdict,
            negative_transfer_detected=neg,
            explanation=expl,
            limitations=limitations,
            reproducibility_seed=seed,
        )

    @staticmethod
    def _default_pattern_feature(X: np.ndarray, pattern: PatternDefinition) -> np.ndarray:
        """Compute stateless fold-safe pattern similarity signal (z-normalized motif or centroid distance)."""
        if pattern.representations.temporal and isinstance(pattern.representations.temporal.get("shape_vector"), list):
            shape = np.asarray(pattern.representations.temporal["shape_vector"], dtype=float)
            w = len(shape)
            if X.shape[1] >= w:
                dists = []
                for row in X:
                    best = np.inf
                    for i in range(X.shape[1] - w + 1):
                        win = row[i : i + w]
                        std = float(np.std(win))
                        zw = (win - float(np.mean(win))) / std if std > 1e-8 else np.zeros_like(win)
                        d = float(np.linalg.norm(zw - shape))
                        best = min(best, d)
                    dists.append(1.0 / (1.0 + best))
                return np.asarray(dists, dtype=float).reshape(-1, 1)

        if pattern.representations.numerical_features:
            vals = list(pattern.representations.numerical_features.values())
            k = min(X.shape[1], len(vals))
            if k > 0:
                ref = np.asarray(vals[:k], dtype=float)
                dists = np.linalg.norm(X[:, :k] - ref, axis=1, keepdims=True)
                return 1.0 / (1.0 + dists)

        return np.zeros((len(X), 1), dtype=float)
