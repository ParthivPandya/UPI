"""Plugin interface and candidate container for Pattern Discovery Algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from veripattern.core.models import (
    DetectorImplementation,
    EvidenceBundle,
    Modality,
    PatternDefinition,
    PatternOccurrence,
)
from veripattern.ingestion.engine import DatasetBundle


class DiscoveryCandidate(BaseModel):
    """Output of a discovery algorithm before independent validation."""

    pattern: PatternDefinition
    occurrences: list[PatternOccurrence] = Field(default_factory=list)
    initial_evidence: EvidenceBundle | None = None
    detector: DetectorImplementation
    is_novel: bool = False


class DiscoveryAlgorithm(ABC):
    """Standard plugin interface required for every UPI discovery algorithm."""

    algorithm_id: str = "base"
    algorithm_version: str = "1.0.0"
    supported_modalities: tuple[Modality, ...] = ()
    input_requirements: dict[str, Any] = {}
    output_schema: dict[str, Any] = {"type": "list[DiscoveryCandidate]"}
    parameters: dict[str, Any] = {}
    complexity: str = "O(n)"
    license: str = "Apache-2.0"
    known_limitations: list[str] = []

    def metadata(self) -> DetectorImplementation:
        """Return formal DetectorImplementation metadata."""
        return DetectorImplementation(
            algorithm_id=self.algorithm_id,
            algorithm_version=self.algorithm_version,
            supported_modalities=list(self.supported_modalities),
            input_requirements=dict(self.input_requirements),
            output_schema=dict(self.output_schema),
            parameters=dict(self.parameters),
            complexity=self.complexity,
            license=self.license,
            known_limitations=list(self.known_limitations),
        )

    @abstractmethod
    def discover(self, dataset: DatasetBundle, **kwargs: Any) -> list[DiscoveryCandidate]:
        """Discover candidate patterns from an ingested DatasetBundle."""
