"""Optional DuckDB analytical storage adapter for fast vectorized occurrence scans."""

from __future__ import annotations

import threading
from pathlib import Path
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
from veripattern.storage.base import StorageBackend
from veripattern.storage.sqlite_backend import SQLiteStorageBackend


class DuckDBAnalyticalStorageBackend(StorageBackend):
    """
    Hybrid embedded analytical backend:
    Delegates transactional metadata to SQLiteStorageBackend and routes
    high-volume PatternOccurrence analytics through DuckDB (MIT license, zero-ops).
    """

    def __init__(self, sqlite_path: str | Path = ":memory:", duckdb_path: str | Path = ":memory:") -> None:
        try:
            import duckdb  # type: ignore
        except ImportError as exc:
            raise ImportError("DuckDBAnalyticalStorageBackend requires `pip install duckdb`.") from exc
        self._meta = SQLiteStorageBackend(sqlite_path)
        self._duck = duckdb.connect(str(duckdb_path))
        self._lock = threading.RLock()
        self.initialize()

    def initialize(self) -> None:
        self._meta.initialize()
        with self._lock:
            self._duck.execute(
                """
                CREATE TABLE IF NOT EXISTS upi_occurrences_fast (
                    occurrence_id VARCHAR PRIMARY KEY,
                    pattern_id VARCHAR,
                    pattern_version VARCHAR,
                    dataset_id VARCHAR,
                    observed_at VARCHAR,
                    match_score DOUBLE,
                    payload_json VARCHAR
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._duck.close()
        self._meta.close()

    def save_pattern(self, pattern: PatternDefinition, operation: str = "create", rationale: str = "") -> None:
        self._meta.save_pattern(pattern, operation=operation, rationale=rationale)

    def get_pattern(self, pattern_id: str) -> PatternDefinition | None:
        return self._meta.get_pattern(pattern_id)

    def list_patterns(self, **kwargs: Any) -> list[PatternDefinition]:
        return self._meta.list_patterns(**kwargs)

    def archive_pattern(self, pattern_id: str, reason: str = "") -> bool:
        return self._meta.archive_pattern(pattern_id, reason=reason)

    def list_versions(self, pattern_id: str) -> list[PatternVersion]:
        return self._meta.list_versions(pattern_id)

    def add_occurrences(self, occurrences: list[PatternOccurrence]) -> int:
        if not occurrences:
            return 0
        with self._lock:
            self._duck.executemany(
                "INSERT OR REPLACE INTO upi_occurrences_fast VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        o.occurrence_id,
                        o.pattern_id,
                        o.pattern_version,
                        o.dataset_id,
                        o.observed_at.isoformat(),
                        o.match_score,
                        o.model_dump_json(),
                    )
                    for o in occurrences
                ],
            )
        return len(occurrences)

    def list_occurrences(
        self, pattern_id: str, *, dataset_id: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[PatternOccurrence]:
        with self._lock:
            if dataset_id:
                rows = self._duck.execute(
                    "SELECT payload_json FROM upi_occurrences_fast WHERE pattern_id = ? AND dataset_id = ? LIMIT ? OFFSET ?",
                    [pattern_id, dataset_id, limit, offset],
                ).fetchall()
            else:
                rows = self._duck.execute(
                    "SELECT payload_json FROM upi_occurrences_fast WHERE pattern_id = ? LIMIT ? OFFSET ?",
                    [pattern_id, limit, offset],
                ).fetchall()
        return [PatternOccurrence.model_validate_json(r[0]) for r in rows]

    def count_occurrences(self, pattern_id: str) -> int:
        with self._lock:
            row = self._duck.execute(
                "SELECT COUNT(*) FROM upi_occurrences_fast WHERE pattern_id = ?", [pattern_id]
            ).fetchone()
        return int(row[0]) if row else 0

    def add_evidence(self, evidence: EvidenceBundle) -> None:
        self._meta.add_evidence(evidence)

    def list_evidence(self, pattern_id: str) -> list[EvidenceBundle]:
        return self._meta.list_evidence(pattern_id)

    def add_evaluation(self, evaluation: EvaluationRecord) -> None:
        self._meta.add_evaluation(evaluation)

    def list_evaluations(self, pattern_id: str) -> list[EvaluationRecord]:
        return self._meta.list_evaluations(pattern_id)

    def save_applicability(self, profile: ApplicabilityProfile) -> None:
        self._meta.save_applicability(profile)

    def get_applicability(self, pattern_id: str) -> ApplicabilityProfile | None:
        return self._meta.get_applicability(pattern_id)

    def save_detector(self, detector: DetectorImplementation) -> None:
        self._meta.save_detector(detector)

    def get_detector(self, detector_id: str) -> DetectorImplementation | None:
        return self._meta.get_detector(detector_id)

    def add_relationship(self, rel: PatternRelationship) -> None:
        self._meta.add_relationship(rel)

    def list_relationships(self, pattern_id: str) -> list[PatternRelationship]:
        return self._meta.list_relationships(pattern_id)

    def save_pack(self, pack: PatternPack) -> None:
        self._meta.save_pack(pack)

    def get_pack(self, pack_id: str, version: str | None = None) -> PatternPack | None:
        return self._meta.get_pack(pack_id, version=version)

    def list_packs(self) -> list[PatternPack]:
        return self._meta.list_packs()

    def append_audit_log(self, actor: str, action: str, target_id: str, details: dict[str, Any]) -> None:
        self._meta.append_audit_log(actor, action, target_id, details)

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        return self._meta.list_audit_logs(limit=limit)
