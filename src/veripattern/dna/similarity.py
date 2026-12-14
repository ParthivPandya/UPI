"""Domain similarity adapters and learned similarity scoring over Pattern DNA dimensions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from sklearn.linear_model import LogisticRegression

from veripattern.dna.models import DNAComparisonResult


class DomainSimilarityAdapter(ABC):
    """Allows domains to define custom dimension weights or similarity adjustments."""

    domain: str = "general"

    @abstractmethod
    def dimension_weights(self) -> dict[str, float]:
        """Return custom per-dimension weights for this domain."""


class IndustrialTemporalSimilarityAdapter(DomainSimilarityAdapter):
    domain = "industrial_vibration"

    def dimension_weights(self) -> dict[str, float]:
        return {"temporal": 3.0, "statistical": 1.5, "context": 1.2, "outcome": 1.0}


class SoftwareSimilarityAdapter(DomainSimilarityAdapter):
    domain = "software"

    def dimension_weights(self) -> dict[str, float]:
        return {"structural": 3.0, "relational": 2.0, "semantic": 1.5, "context": 1.0}


class LearnedSimilarityScorer:
    """Learns calibrated weights across the 8 Pattern DNA dimensions from labeled pattern pairs."""

    DIMENSIONS = (
        "structural",
        "semantic",
        "temporal",
        "statistical",
        "relational",
        "context",
        "outcome",
        "modality",
    )

    def __init__(self) -> None:
        self._model = LogisticRegression(max_iter=500, random_state=42)
        self._is_fitted = False

    def _featurize(self, comp: DNAComparisonResult) -> list[float]:
        return [float(comp.dimension_scores.get(d, 0.0)) for d in self.DIMENSIONS]

    def fit(self, comparisons: list[DNAComparisonResult], labels: list[int]) -> LearnedSimilarityScorer:
        X = np.asarray([self._featurize(c) for c in comparisons], dtype=float)
        y = np.asarray(labels, dtype=int)
        self._model.fit(X, y)
        self._is_fitted = True
        return self

    def score(self, comp: DNAComparisonResult) -> float:
        if not self._is_fitted:
            return comp.composite_score or 0.0
        X = np.asarray([self._featurize(comp)], dtype=float)
        return round(float(self._model.predict_proba(X)[0, 1]), 4)

    def learned_weights(self) -> dict[str, float]:
        if not self._is_fitted:
            return {d: 1.0 for d in self.DIMENSIONS}
        coefs = self._model.coef_[0]
        return {d: round(float(w), 4) for d, w in zip(self.DIMENSIONS, coefs)}
