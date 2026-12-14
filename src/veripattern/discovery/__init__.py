"""Engine 2: Pluggable Pattern Discovery Engine across all modalities."""

from veripattern.discovery.audio import AudioDiscoveryAlgorithm
from veripattern.discovery.base import DiscoveryAlgorithm, DiscoveryCandidate
from veripattern.discovery.engine import PatternDiscoveryEngine
from veripattern.discovery.multimodal import CrossModalAlignmentAlgorithm, MultimodalAndMediaDiscoveryAlgorithm
from veripattern.discovery.novelty import NoveltyDetector
from veripattern.discovery.semantic import SemanticDiscoveryAlgorithm
from veripattern.discovery.sequential import SequentialDiscoveryAlgorithm
from veripattern.discovery.software import SoftwareASTDiscoveryAlgorithm
from veripattern.discovery.statistical import StatisticalDiscoveryAlgorithm
from veripattern.discovery.structural import StructuralDiscoveryAlgorithm
from veripattern.discovery.temporal import TemporalDiscoveryAlgorithm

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
