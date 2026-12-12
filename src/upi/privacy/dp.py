"""Differential privacy Laplace mechanism for federated/cross-org aggregate pattern statistics."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel


class PrivacyBudget(BaseModel):
    """Tracks cumulative epsilon privacy budget."""

    total_epsilon: float
    spent_epsilon: float = 0.0

    @property
    def remaining(self) -> float:
        return max(0.0, self.total_epsilon - self.spent_epsilon)

    def consume(self, eps: float) -> None:
        if eps <= 0:
            raise ValueError("Epsilon must be positive.")
        if self.spent_epsilon + eps > self.total_epsilon + 1e-12:
            raise ValueError(f"Privacy budget exceeded: requested {eps}, remaining {self.remaining:.4f}.")
        self.spent_epsilon += eps


def laplace_count(true_count: int, epsilon: float, *, sensitivity: float = 1.0, seed: int | None = None) -> float:
    """Add Laplace(sensitivity/epsilon) noise to an aggregate count."""
    if epsilon <= 0:
        raise ValueError("Epsilon must be > 0.")
    rng = np.random.default_rng(seed)
    scale = sensitivity / epsilon
    noisy = float(true_count) + float(rng.laplace(0.0, scale))
    return max(0.0, round(noisy, 2))


def laplace_rate(
    positive_count: int, total_count: int, epsilon: float, *, seed: int | None = None
) -> float:
    """Compute differentially private rate bounded to [0, 1]."""
    if total_count <= 0:
        return 0.0
    noisy_pos = laplace_count(positive_count, epsilon=epsilon, sensitivity=1.0, seed=seed)
    return round(max(0.0, min(1.0, noisy_pos / total_count)), 4)
