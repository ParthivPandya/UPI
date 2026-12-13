"""DetectorRegistry resolving the compatible PatternDetector for every PatternFamily."""

from __future__ import annotations

from upi.core.models import PatternDefinition, PatternFamily, PatternOccurrence
from upi.detectors.base import PatternDetector
from upi.detectors.plugins import (
    GraphPatternDetector,
    MultimodalPatternDetector,
    SemanticPatternDetector,
    SequentialPatternDetector,
    SoftwareASTPatternDetector,
    StatisticalPatternDetector,
    TemporalPatternDetector,
)
from upi.ingestion.engine import DatasetBundle


class DetectorRegistry:
    """Resolves typed PatternDetector implementations by PatternFamily or custom plugin registration."""

    def __init__(self) -> None:
        self._by_family: dict[PatternFamily, PatternDetector] = {}
        self._by_name: dict[str, PatternDetector] = {}
        for det in (
            TemporalPatternDetector(),
            StatisticalPatternDetector(),
            SequentialPatternDetector(),
            GraphPatternDetector(),
            SemanticPatternDetector(),
            SoftwareASTPatternDetector(),
            MultimodalPatternDetector(),
        ):
            self.register(det)

    def register(self, detector: PatternDetector) -> None:
        self._by_name[detector.detector_name] = detector
        for fam in detector.supported_families:
            self._by_family[fam] = detector

    def resolve(self, pattern: PatternDefinition) -> PatternDetector:
        det = self._by_family.get(pattern.pattern_family)
        if det is not None:
            return det
        return StatisticalPatternDetector()

    def get_by_name(self, name: str) -> PatternDetector | None:
        return self._by_name.get(name)

    def scan(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        return self.resolve(pattern).scan(pattern, dataset)
