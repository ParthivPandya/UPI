"""Universal Pattern Detector base contract separating knowledge from executable detection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from upi.core.models import Modality, PatternDefinition, PatternFamily, PatternOccurrence
from upi.ingestion.engine import DatasetBundle


class PatternDetector(ABC):
    """Contract implemented by family/modality-specific UPI pattern detectors."""

    detector_name: str = "upi.detector.base"
    version: str = "1.0.0"
    supported_families: tuple[PatternFamily, ...] = ()
    supported_modalities: tuple[Modality, ...] = ()

    def is_compatible(
        self,
        pattern: PatternDefinition,
        dataset_schema: dict[str, Any],
    ) -> tuple[bool, list[str]]:
        """Verify schema/modality compatibility without mutating or executing unsafe code."""
        issues: list[str] = []
        mod_val = dataset_schema.get("modality")
        if mod_val and self.supported_modalities and Modality(mod_val) not in self.supported_modalities:
            issues.append(f"Detector '{self.detector_name}' does not support modality '{mod_val}'.")
        cols = dataset_schema.get("columns")
        if isinstance(cols, list) and pattern.structure.attributes:
            missing = [a for a in pattern.structure.attributes if a not in cols]
            if missing:
                issues.append(f"Missing required attributes: {', '.join(missing)}.")
        return len(issues) == 0, issues

    def fit(self, pattern: PatternDefinition, X: Any, y: Any = None) -> PatternDetector:
        """Fit detector parameters strictly on training data (stateless default no-op)."""
        return self

    @abstractmethod
    def transform(self, pattern: PatternDefinition, X: Any) -> np.ndarray:
        """Produce 2D numeric pattern-signal features (n_samples, k) for downstream ML pipelines."""

    def scan(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        """Scan an ingested DatasetBundle to emit individual PatternOccurrence records."""
        return []

    def explain(self, pattern: PatternDefinition, X: Any) -> list[str]:
        """Return human-readable explanation of signals emitted by this detector."""
        return [f"Detector '{self.detector_name}@{self.version}' applied to pattern '{pattern.pattern_id}'."]

    def evaluate(self, pattern: PatternDefinition, dataset: DatasetBundle) -> dict[str, float]:
        """Compute quick occurrence density / match score statistics on dataset."""
        occs = self.scan(pattern, dataset)
        scores = [o.match_score for o in occs]
        return {
            "occurrence_count": float(len(occs)),
            "mean_match_score": round(float(np.mean(scores)), 4) if scores else 0.0,
        }
