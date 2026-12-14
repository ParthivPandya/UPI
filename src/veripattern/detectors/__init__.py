"""Universal Detector Plugin package."""

from veripattern.detectors.base import PatternDetector, UnsupportedDetectorError
from veripattern.detectors.plugins import (
    GraphPatternDetector,
    MultimodalPatternDetector,
    SemanticPatternDetector,
    SequentialPatternDetector,
    SoftwareASTPatternDetector,
    StatisticalPatternDetector,
    TemporalPatternDetector,
)
from veripattern.detectors.registry import DetectorRegistry

__all__ = [
    "DetectorRegistry",
    "GraphPatternDetector",
    "MultimodalPatternDetector",
    "PatternDetector",
    "SemanticPatternDetector",
    "SequentialPatternDetector",
    "SoftwareASTPatternDetector",
    "StatisticalPatternDetector",
    "TemporalPatternDetector",
    "UnsupportedDetectorError",
]
