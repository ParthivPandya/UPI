"""Executable OccurrenceScanner delegating cleanly to the Universal DetectorRegistry."""

from __future__ import annotations

from veripattern.core.models import PatternDefinition, PatternOccurrence
from veripattern.detectors.registry import DetectorRegistry
from veripattern.ingestion.engine import DatasetBundle


class OccurrenceScanner:
    """Executes resolved pattern detectors over unseen DatasetBundles to emit PatternOccurrence records."""

    def __init__(self, registry: DetectorRegistry | None = None) -> None:
        self.registry = registry or DetectorRegistry()

    def find_occurrences(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        return self.registry.scan(pattern, dataset)
