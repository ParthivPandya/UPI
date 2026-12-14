"""Abstract StorageBackend interface for replaceable pattern registry persistence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from veripattern.core.models import (
    ApplicabilityProfile,
    DetectorImplementation,
    EvaluationRecord,
    EvidenceBundle,
    PatternDefinition,
    PatternOccurrence,
    PatternPack,
    PatternRelationship,
    PatternVersion,
)


class StorageBackend(ABC):
    """Replaceable storage interface for UPI entities."""

    @abstractmethod
    def initialize(self) -> None:
        """Create tables/indexes if they do not exist."""

    # --- Pattern Definitions & Versions ---
    @abstractmethod
    def save_pattern(self, pattern: PatternDefinition, operation: str = "create", rationale: str = "") -> None:
        """Persist a PatternDefinition and record an immutable PatternVersion snapshot."""

    @abstractmethod
    def get_pattern(self, pattern_id: str) -> PatternDefinition | None:
        """Retrieve the latest version of a PatternDefinition."""

    @abstractmethod
    def list_patterns(
        self,
        *,
        domain: str | None = None,
        modality: str | None = None,
        pattern_family: str | None = None,
        verification_state: str | None = None,
        visibility: str | None = None,
        tenant_id: str | None = None,
        viewer_tenant_id: str | None = None,
        query: str | None = None,
        include_archived: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[PatternDefinition]:
        """Filter and paginate patterns."""

    @abstractmethod
    def archive_pattern(self, pattern_id: str, reason: str = "") -> bool:
        """Soft-archive (deprecate) a pattern without destroying provenance."""

    @abstractmethod
    def list_versions(self, pattern_id: str) -> list[PatternVersion]:
        """Return immutable version history for a pattern."""

    # --- Occurrences (decoupled from PatternDefinition) ---
    @abstractmethod
    def add_occurrences(self, occurrences: list[PatternOccurrence]) -> int:
        """Batch-insert PatternOccurrence records."""

    @abstractmethod
    def list_occurrences(
        self, pattern_id: str, *, dataset_id: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[PatternOccurrence]:
        """List occurrences for a pattern."""

    @abstractmethod
    def count_occurrences(self, pattern_id: str) -> int:
        """Count total occurrences for a pattern."""

    # --- Evidence & Evaluations ---
    @abstractmethod
    def add_evidence(self, evidence: EvidenceBundle) -> None:
        """Store an EvidenceBundle."""

    @abstractmethod
    def list_evidence(self, pattern_id: str) -> list[EvidenceBundle]:
        """List all EvidenceBundles for a pattern."""

    @abstractmethod
    def add_evaluation(self, evaluation: EvaluationRecord) -> None:
        """Store an immutable EvaluationRecord."""

    @abstractmethod
    def list_evaluations(self, pattern_id: str) -> list[EvaluationRecord]:
        """List all EvaluationRecords for a pattern."""

    # --- Applicability, Detectors, Relationships, Packs ---
    @abstractmethod
    def save_applicability(self, profile: ApplicabilityProfile) -> None:
        """Save or update an ApplicabilityProfile."""

    @abstractmethod
    def get_applicability(self, pattern_id: str) -> ApplicabilityProfile | None:
        """Get ApplicabilityProfile for a pattern."""

    @abstractmethod
    def save_detector(self, detector: DetectorImplementation) -> None:
        """Save detector metadata."""

    @abstractmethod
    def get_detector(self, detector_id: str) -> DetectorImplementation | None:
        """Retrieve detector metadata."""

    @abstractmethod
    def add_relationship(self, rel: PatternRelationship) -> None:
        """Store a PatternRelationship."""

    @abstractmethod
    def list_relationships(self, pattern_id: str) -> list[PatternRelationship]:
        """List relationships where pattern_id is source or target."""

    @abstractmethod
    def save_pack(self, pack: PatternPack) -> None:
        """Store a PatternPack manifest."""

    @abstractmethod
    def get_pack(self, pack_id: str, version: str | None = None) -> PatternPack | None:
        """Retrieve a PatternPack."""

    @abstractmethod
    def list_packs(self) -> list[PatternPack]:
        """List installed/registered PatternPacks."""

    # --- Audit & Security ---
    @abstractmethod
    def append_audit_log(self, actor: str, action: str, target_id: str, details: dict[str, Any]) -> None:
        """Append an immutable audit log entry."""

    @abstractmethod
    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        """List recent audit log entries."""
