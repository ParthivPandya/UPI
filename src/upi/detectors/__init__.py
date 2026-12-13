"""Universal Detector Plugin package."""

from upi.detectors.base import PatternDetector, UnsupportedDetectorError
from upi.detectors.plugins import (
    GraphPatternDetector,
    MultimodalPatternDetector,
    SemanticPatternDetector,
    SequentialPatternDetector,
    SoftwareASTPatternDetector,
    StatisticalPatternDetector,
    TemporalPatternDetector,
)
from upi.detectors.registry import DetectorRegistry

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
