"""Engine 2: Pluggable Pattern Discovery Engine across all modalities."""

from upi.discovery.audio import AudioDiscoveryAlgorithm
from upi.discovery.base import DiscoveryAlgorithm, DiscoveryCandidate
from upi.discovery.engine import PatternDiscoveryEngine
from upi.discovery.multimodal import CrossModalAlignmentAlgorithm, MultimodalAndMediaDiscoveryAlgorithm
from upi.discovery.novelty import NoveltyDetector
from upi.discovery.semantic import SemanticDiscoveryAlgorithm
from upi.discovery.sequential import SequentialDiscoveryAlgorithm
from upi.discovery.software import SoftwareASTDiscoveryAlgorithm
from upi.discovery.statistical import StatisticalDiscoveryAlgorithm
from upi.discovery.structural import StructuralDiscoveryAlgorithm
from upi.discovery.temporal import TemporalDiscoveryAlgorithm

__all__ = [
    "AudioDiscoveryAlgorithm",
    "CrossModalAlignmentAlgorithm",
    "DiscoveryAlgorithm",
    "DiscoveryCandidate",
    "MultimodalAndMediaDiscoveryAlgorithm",
    "NoveltyDetector",
    "PatternDiscoveryEngine",
    "SemanticDiscoveryAlgorithm",
    "SequentialDiscoveryAlgorithm",
    "SoftwareASTDiscoveryAlgorithm",
    "StatisticalDiscoveryAlgorithm",
    "StructuralDiscoveryAlgorithm",
    "TemporalDiscoveryAlgorithm",
]
