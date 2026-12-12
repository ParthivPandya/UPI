"""Controlled cross-domain transferability assessment and negative-transfer detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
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
    baseline_mean: float
    baseline_std: float
    pattern_assisted_mean: float
    pattern_assisted_std: float
    performance_delta: float
    p_value: float
    verdict: str  # positive_transfer | neutral | negative_transfer
    negative_transfer_detected: bool
    explanation: str
    reproducibility_seed: int = 42


class TransferabilityEngine:
    """
    Evaluates whether patterns discovered in one domain help another domain
    using controlled baseline comparisons and explicit negative-transfer detection.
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

    def evaluate_transfer(
        self,
        pattern: PatternDefinition,
        X_target: np.ndarray,
        y_target: np.ndarray,
        *,
        target_domain: str = "target",
        pattern_feature_fn: Any = None,
        n_splits: int = 5,
        seed: int = 42,
    ) -> TransferExperimentReport:
        """
        Run a controlled k-fold experiment:
          - Baseline: model trained from scratch on X_target
          - Assisted: model trained on X_target + pattern-derived signal
        Detects positive transfer, neutral, or negative transfer.
        """
        X = np.asarray(X_target, dtype=float)
        y = np.asarray(y_target)
        unique_y = np.unique(y)
        is_clf = len(unique_y) <= 10 and np.all(np.equal(np.mod(unique_y, 1), 0))

        # Construct pattern-derived feature(s)
        if pattern_feature_fn is not None:
            pat_feat = np.asarray(pattern_feature_fn(X, pattern), dtype=float).reshape(len(X), -1)
        else:
            pat_feat = self._default_pattern_feature(X, pattern)

        X_aug = np.hstack([X, pat_feat])

        if is_clf:
            cv = StratifiedKFold(n_splits=min(n_splits, max(2, len(y) // 4)), shuffle=True, random_state=seed)
            metric_name = "accuracy"
        else:
            cv = KFold(n_splits=min(n_splits, max(2, len(y) // 4)), shuffle=True, random_state=seed)
            metric_name = "r2"

        base_scores: list[float] = []
        aug_scores: list[float] = []

        for train_idx, test_idx in cv.split(X, y):
            scaler_b = StandardScaler()
            Xb_tr = scaler_b.fit_transform(X[train_idx])
            Xb_te = scaler_b.transform(X[test_idx])

            scaler_a = StandardScaler()
            Xa_tr = scaler_a.fit_transform(X_aug[train_idx])
            Xa_te = scaler_a.transform(X_aug[test_idx])

            if is_clf:
                mb = LogisticRegression(max_iter=500, random_state=seed)
                ma = LogisticRegression(max_iter=500, random_state=seed)
            else:
                mb = Ridge(alpha=1.0)
                ma = Ridge(alpha=1.0)

            mb.fit(Xb_tr, y[train_idx])
            ma.fit(Xa_tr, y[train_idx])
            base_scores.append(float(mb.score(Xb_te, y[test_idx])))
            aug_scores.append(float(ma.score(Xa_te, y[test_idx])))

        b_mean = float(np.mean(base_scores))
        b_std = float(np.std(base_scores))
        a_mean = float(np.mean(aug_scores))
        a_std = float(np.std(aug_scores))
        delta = a_mean - b_mean

        if len(base_scores) >= 2 and not np.allclose(base_scores, aug_scores):
            _, p_val = stats.ttest_rel(aug_scores, base_scores)
            p_val = float(p_val) if np.isfinite(p_val) else 1.0
        else:
            p_val = 1.0

        if delta < -0.01:
            verdict = "negative_transfer"
            neg = True
            expl = (
                f"Negative transfer detected: pattern assistance degraded {metric_name} by {delta:+.4f} "
                f"({b_mean:.4f} -> {a_mean:.4f}). Do NOT apply this pattern to '{target_domain}'."
            )
        elif delta > 0.01:
            verdict = "positive_transfer"
            neg = False
            expl = (
                f"Positive transfer observed: pattern assistance improved {metric_name} by {delta:+.4f} "
                f"({b_mean:.4f} -> {a_mean:.4f}, p={p_val:.4f})."
            )
        else:
            verdict = "neutral"
            neg = False
            expl = (
                f"Neutral transfer: delta={delta:+.4f} within noise threshold "
                f"({b_mean:.4f} vs {a_mean:.4f})."
            )

        return TransferExperimentReport(
            source_pattern_id=pattern.pattern_id,
            target_domain=target_domain,
            task_type="classification" if is_clf else "regression",
            metric_name=metric_name,
            baseline_mean=round(b_mean, 4),
            baseline_std=round(b_std, 4),
            pattern_assisted_mean=round(a_mean, 4),
            pattern_assisted_std=round(a_std, 4),
            performance_delta=round(delta, 4),
            p_value=round(p_val, 6),
            verdict=verdict,
            negative_transfer_detected=neg,
            explanation=expl,
            reproducibility_seed=seed,
        )

    @staticmethod
    def _default_pattern_feature(X: np.ndarray, pattern: PatternDefinition) -> np.ndarray:
        """Compute pattern-derived feature: z-normalized motif similarity or centroid distance."""
        if pattern.representations.temporal and isinstance(pattern.representations.temporal.get("shape_vector"), list):
            shape = np.asarray(pattern.representations.temporal["shape_vector"], dtype=float)
            w = len(shape)
            if X.shape[1] >= w:
                # Sliding min distance to motif shape across each row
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
