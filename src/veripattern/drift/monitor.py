"""Distribution, frequency, outcome, and performance drift detection with regression guards."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats

from veripattern.core.models import PatternDefinition


class DriftReport(BaseModel):
    """Structured drift assessment."""

    pattern_id: str | None = None
    drift_detected: bool
    drift_type: str  # input_distribution | frequency | outcome | performance | none
    statistic: float
    p_value: float | None = None
    severity: str  # low | medium | high
    recommendation: str
    details: dict[str, float] = Field(default_factory=dict)


class DriftMonitor:
    """Monitors data distribution, pattern frequency, and outcome drift."""

    def detect_input_drift(
        self, reference: np.ndarray, current: np.ndarray, *, alpha: float = 0.01
    ) -> DriftReport:
        ref = np.asarray(reference, dtype=float).ravel()
        cur = np.asarray(current, dtype=float).ravel()
        if len(ref) < 5 or len(cur) < 5:
            return DriftReport(
                drift_detected=False,
                drift_type="none",
                statistic=0.0,
                severity="low",
                recommendation="Insufficient samples for KS drift test.",
            )
        ks_stat, p_val = stats.ks_2samp(ref, cur)
        detected = bool(p_val < alpha)
        severity = "high" if ks_stat > 0.35 else ("medium" if ks_stat > 0.2 else "low")
        return DriftReport(
            drift_detected=detected,
            drift_type="input_distribution" if detected else "none",
            statistic=round(float(ks_stat), 4),
            p_value=round(float(p_val), 6),
            severity=severity,
            recommendation=(
                "Input distribution shifted; re-evaluate pattern applicability before trusting outputs."
                if detected
                else "No significant input distribution drift."
            ),
            details={"mean_shift": round(float(np.mean(cur) - np.mean(ref)), 4)},
        )

    def detect_frequency_drift(
        self,
        pattern: PatternDefinition,
        baseline_rate: float,
        current_rate: float,
        *,
        rel_threshold: float = 0.35,
    ) -> DriftReport:
        denom = max(1e-6, baseline_rate)
        rel_change = abs(current_rate - baseline_rate) / denom
        detected = rel_change >= rel_threshold
        return DriftReport(
            pattern_id=pattern.pattern_id,
            drift_detected=detected,
            drift_type="frequency" if detected else "none",
            statistic=round(rel_change, 4),
            severity="high" if rel_change > 0.6 else ("medium" if detected else "low"),
            recommendation=(
                "Pattern occurrence frequency shifted significantly; inspect for context or population drift."
                if detected
                else "Pattern frequency stable."
            ),
            details={"baseline_rate": baseline_rate, "current_rate": current_rate},
        )

    def check_regression(
        self, baseline_scores: dict[str, float], new_scores: dict[str, float], *, max_drop: float = 0.05
    ) -> dict[str, bool]:
        """Protect against catastrophic forgetting by verifying previously validated patterns do not regress."""
        passed: dict[str, bool] = {}
        for pid, old_val in baseline_scores.items():
            new_val = new_scores.get(pid, 0.0)
            passed[pid] = (old_val - new_val) <= max_drop
        return passed

    def detect_outcome_drift(
        self,
        pattern: PatternDefinition,
        baseline_effect: float,
        current_effect: float,
        *,
        abs_threshold: float = 0.2,
    ) -> DriftReport:
        """Detect degradation or sign-flip in the pattern's relationship to its expected outcome."""
        delta = abs(current_effect - baseline_effect)
        sign_flip = (baseline_effect * current_effect) < 0
        detected = delta >= abs_threshold or sign_flip
        return DriftReport(
            pattern_id=pattern.pattern_id,
            drift_detected=detected,
            drift_type="outcome" if detected else "none",
            statistic=round(delta, 4),
            severity="high" if sign_flip or delta > 0.4 else ("medium" if detected else "low"),
            recommendation=(
                "Outcome relationship drifted or flipped sign; mark pattern for re-evaluation."
                if detected
                else "Outcome relationship stable."
            ),
            details={"baseline_effect": baseline_effect, "current_effect": current_effect, "sign_flip": float(sign_flip)},
        )

    def detect_quality_drift(
        self, baseline_missing_ratio: float, current_missing_ratio: float, *, max_increase: float = 0.1
    ) -> DriftReport:
        """Detect data-quality degradation (spike in missingness)."""
        inc = current_missing_ratio - baseline_missing_ratio
        detected = inc > max_increase
        return DriftReport(
            drift_detected=detected,
            drift_type="performance" if detected else "none",
            statistic=round(max(0.0, inc), 4),
            severity="high" if inc > 0.25 else ("medium" if detected else "low"),
            recommendation="Data quality degraded (missingness spiked); pause automatic updates." if detected else "Data quality stable.",
        )

    def measure_drift_delay(
        self, stream: np.ndarray, true_change_idx: int, *, ref_size: int = 30, win_size: int = 20
    ) -> int | None:
        """Benchmark helper: compute how many samples after `true_change_idx` KS drift triggers."""
        ref = stream[:ref_size]
        for idx in range(max(ref_size, true_change_idx), len(stream) - win_size + 1):
            rep = self.detect_input_drift(ref, stream[idx : idx + win_size])
            if rep.drift_detected:
                return int(idx - true_change_idx)
        return None
