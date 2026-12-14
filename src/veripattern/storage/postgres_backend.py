"""Optional PostgreSQL (+ optional pgvector) storage backend adapter with full StorageBackend parity."""

from __future__ import annotations

import json
from datetime import datetime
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


class PostgreSQLStorageBackend(StorageBackend):
    """
    PostgreSQL storage adapter (uses psycopg2 when a DSN is provided).
    Supports optional pgvector extension if `enable_pgvector=True`.
    Note: PostgreSQL is optional; SQLiteStorageBackend is the default local-first backend.
    """

    def __init__(self, dsn: str, *, enable_pgvector: bool = False, embedding_dim: int = 384) -> None:
        try:
            import psycopg2  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "PostgreSQLStorageBackend requires 'psycopg2-binary'. "
                "Install with `pip install veripattern[postgres]`."
            ) from exc
        self._dsn = dsn
        self._enable_pgvector = enable_pgvector
        self._embedding_dim = embedding_dim
        self._conn = psycopg2.connect(dsn)
        self.initialize()

    def close(self) -> None:
        if getattr(self, "_conn", None) is not None:
            self._conn.close()

    def initialize(self) -> None:
        with self._conn.cursor() as cur:
            if self._enable_pgvector:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS upi_pattern_vectors (
                        pattern_id TEXT PRIMARY KEY,
                        embedding vector({int(self._embedding_dim)}) NOT NULL
                    );
                    """
                )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS upi_patterns (
                    pattern_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    pattern_family TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    verification_state TEXT NOT NULL,
                    visibility TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    deprecated BOOLEAN NOT NULL DEFAULT FALSE,
                    payload_json JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                );
                CREATE TABLE IF NOT EXISTS upi_pattern_versions (
                    version_id TEXT PRIMARY KEY,
                    pattern_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    parent_version TEXT,
                    operation TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    snapshot_json JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    created_by TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS upi_occurrences (
                    occurrence_id TEXT PRIMARY KEY,
                    pattern_id TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    payload_json JSONB NOT NULL,
                    observed_at TIMESTAMPTZ NOT NULL
                );
                CREATE TABLE IF NOT EXISTS upi_evidence (
                    evidence_id TEXT PRIMARY KEY,
                    pattern_id TEXT NOT NULL,
                    polarity TEXT NOT NULL,
                    payload_json JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL
                );
                CREATE TABLE IF NOT EXISTS upi_evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    pattern_id TEXT NOT NULL,
                    payload_json JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL
                );
                CREATE TABLE IF NOT EXISTS upi_applicability (
                    pattern_id TEXT PRIMARY KEY,
                    payload_json JSONB NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                );
                CREATE TABLE IF NOT EXISTS upi_detectors (
                    detector_id TEXT PRIMARY KEY,
                    algorithm_id TEXT NOT NULL,
                    payload_json JSONB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS upi_relationships (
                    relationship_id TEXT PRIMARY KEY,
                    source_pattern_id TEXT NOT NULL,
                    target_pattern_id TEXT NOT NULL,
                    payload_json JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL
                );
                CREATE TABLE IF NOT EXISTS upi_pattern_packs (
                    pack_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    payload_json JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (pack_id, version)
                );
                CREATE TABLE IF NOT EXISTS upi_audit_logs (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    details_json JSONB NOT NULL
                );
                """
            )
        self._conn.commit()

    def save_pattern(self, pattern: PatternDefinition, operation: str = "create", rationale: str = "") -> None:
        existing = self.get_pattern(pattern.pattern_id)
        parent_ver = existing.version if existing else None
        ver = PatternVersion(
            pattern_id=pattern.pattern_id,
            version=pattern.version,
            parent_version=parent_ver,
            operation=operation,
            rationale=rationale or f"Pattern {operation}",
            snapshot=pattern.model_dump(mode="json"),
            created_by=pattern.contributor,
        )
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO upi_patterns (
                    pattern_id, name, pattern_family, domain, modality,
                    verification_state, visibility, tenant_id, deprecated,
                    payload_json, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (pattern_id) DO UPDATE SET
                    name = EXCLUDED.name,
                    verification_state = EXCLUDED.verification_state,
                    deprecated = EXCLUDED.deprecated,
                    payload_json = EXCLUDED.payload_json,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    pattern.pattern_id,
                    pattern.name,
                    pattern.pattern_family.value,
                    pattern.context.domain,
                    pattern.context.modality.value,
                    pattern.lifecycle.verification_state.value,
                    pattern.visibility.value,
                    pattern.tenant_id,
                    pattern.lifecycle.deprecated,
                    pattern.model_dump_json(),
                    pattern.created_at,
                    pattern.updated_at,
                ),
            )
            cur.execute(
                """
                INSERT INTO upi_pattern_versions (
                    version_id, pattern_id, version, parent_version, operation,
                    rationale, snapshot_json, created_at, created_by
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                """,
                (
                    ver.version_id,
                    ver.pattern_id,
                    ver.version,
                    ver.parent_version,
                    ver.operation,
                    ver.rationale,
                    json.dumps(ver.snapshot),
                    ver.created_at,
                    ver.created_by,
                ),
            )
        self._conn.commit()

    def get_pattern(self, pattern_id: str) -> PatternDefinition | None:
        with self._conn.cursor() as cur:
            cur.execute("SELECT payload_json::text FROM upi_patterns WHERE pattern_id = %s", (pattern_id,))
            row = cur.fetchone()
            return PatternDefinition.model_validate_json(row[0]) if row else None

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
        like = f"%{query}%" if query else None
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT payload_json::text FROM upi_patterns
                WHERE (%s = TRUE OR deprecated = FALSE)
                  AND (%s IS NULL OR domain = %s)
                  AND (%s IS NULL OR modality = %s)
                  AND (%s IS NULL OR pattern_family = %s)
                  AND (%s IS NULL OR verification_state = %s)
                  AND (%s IS NULL OR visibility = %s)
                  AND (%s IS NULL OR tenant_id = %s)
                  AND (%s IS NULL OR visibility = 'public' OR tenant_id = %s)
                  AND (%s IS NULL OR name ILIKE %s OR payload_json::text ILIKE %s)
                ORDER BY updated_at DESC LIMIT %s OFFSET %s
                """,
                (
                    include_archived,
                    domain, domain,
                    modality, modality,
                    pattern_family, pattern_family,
                    verification_state, verification_state,
                    visibility, visibility,
                    tenant_id, tenant_id,
                    viewer_tenant_id, viewer_tenant_id,
                    like, like, like,
                    limit, offset,
                ),
            )
            return [PatternDefinition.model_validate_json(r[0]) for r in cur.fetchall()]

    def archive_pattern(self, pattern_id: str, reason: str = "") -> bool:
        with self._conn.cursor() as cur:
            cur.execute("UPDATE upi_patterns SET deprecated = TRUE WHERE pattern_id = %s", (pattern_id,))
            updated = cur.rowcount > 0
        self._conn.commit()
        return updated

    def list_versions(self, pattern_id: str) -> list[PatternVersion]:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT version_id, pattern_id, version, parent_version, operation,
                       rationale, snapshot_json::text, created_at, created_by
                FROM upi_pattern_versions WHERE pattern_id = %s ORDER BY created_at ASC
                """,
                (pattern_id,),
            )
            return [
                PatternVersion(
                    version_id=r[0],
                    pattern_id=r[1],
                    version=r[2],
                    parent_version=r[3],
                    operation=r[4],
                    rationale=r[5],
                    snapshot=json.loads(r[6]),
                    created_at=r[7] if isinstance(r[7], datetime) else datetime.fromisoformat(str(r[7])),
                    created_by=r[8],
                )
                for r in cur.fetchall()
            ]

    def add_occurrences(self, occurrences: list[PatternOccurrence]) -> int:
        with self._conn.cursor() as cur:
            for o in occurrences:
                cur.execute(
                    "INSERT INTO upi_occurrences (occurrence_id, pattern_id, dataset_id, payload_json, observed_at) VALUES (%s, %s, %s, %s::jsonb, %s)",
                    (o.occurrence_id, o.pattern_id, o.dataset_id, o.model_dump_json(), o.observed_at),
                )
        self._conn.commit()
        return len(occurrences)

    def list_occurrences(
        self, pattern_id: str, *, dataset_id: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[PatternOccurrence]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT payload_json::text FROM upi_occurrences WHERE pattern_id = %s AND (%s IS NULL OR dataset_id = %s) LIMIT %s OFFSET %s",
                (pattern_id, dataset_id, dataset_id, limit, offset),
            )
            return [PatternOccurrence.model_validate_json(r[0]) for r in cur.fetchall()]

    def count_occurrences(self, pattern_id: str) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM upi_occurrences WHERE pattern_id = %s", (pattern_id,))
            return int(cur.fetchone()[0])

    def add_evidence(self, evidence: EvidenceBundle) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO upi_evidence (evidence_id, pattern_id, polarity, payload_json, created_at) VALUES (%s, %s, %s, %s::jsonb, %s)",
                (evidence.evidence_id, evidence.pattern_id, evidence.polarity.value, evidence.model_dump_json(), evidence.created_at),
            )
        self._conn.commit()

    def list_evidence(self, pattern_id: str) -> list[EvidenceBundle]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT payload_json::text FROM upi_evidence WHERE pattern_id = %s ORDER BY created_at ASC", (pattern_id,))
            return [EvidenceBundle.model_validate_json(r[0]) for r in cur.fetchall()]

    def add_evaluation(self, evaluation: EvaluationRecord) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO upi_evaluations (evaluation_id, pattern_id, payload_json, created_at) VALUES (%s, %s, %s::jsonb, %s)",
                (evaluation.evaluation_id, evaluation.pattern_id, evaluation.model_dump_json(), evaluation.created_at),
            )
        self._conn.commit()

    def list_evaluations(self, pattern_id: str) -> list[EvaluationRecord]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT payload_json::text FROM upi_evaluations WHERE pattern_id = %s ORDER BY created_at ASC", (pattern_id,))
            return [EvaluationRecord.model_validate_json(r[0]) for r in cur.fetchall()]

    def save_applicability(self, profile: ApplicabilityProfile) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO upi_applicability (pattern_id, payload_json, updated_at)
                VALUES (%s, %s::jsonb, %s)
                ON CONFLICT (pattern_id) DO UPDATE SET payload_json = EXCLUDED.payload_json, updated_at = EXCLUDED.updated_at
                """,
                (profile.pattern_id, profile.model_dump_json(), profile.updated_at),
            )
        self._conn.commit()

    def get_applicability(self, pattern_id: str) -> ApplicabilityProfile | None:
        with self._conn.cursor() as cur:
            cur.execute("SELECT payload_json::text FROM upi_applicability WHERE pattern_id = %s", (pattern_id,))
            row = cur.fetchone()
            return ApplicabilityProfile.model_validate_json(row[0]) if row else None

    def save_detector(self, detector: DetectorImplementation) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO upi_detectors (detector_id, algorithm_id, payload_json)
                VALUES (%s, %s, %s::jsonb)
                ON CONFLICT (detector_id) DO UPDATE SET payload_json = EXCLUDED.payload_json
                """,
                (detector.detector_id, detector.algorithm_id, detector.model_dump_json()),
            )
        self._conn.commit()

    def get_detector(self, detector_id: str) -> DetectorImplementation | None:
        with self._conn.cursor() as cur:
            cur.execute("SELECT payload_json::text FROM upi_detectors WHERE detector_id = %s", (detector_id,))
            row = cur.fetchone()
            return DetectorImplementation.model_validate_json(row[0]) if row else None

    def add_relationship(self, rel: PatternRelationship) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO upi_relationships (relationship_id, source_pattern_id, target_pattern_id, payload_json, created_at) VALUES (%s, %s, %s, %s::jsonb, %s)",
                (rel.relationship_id, rel.source_pattern_id, rel.target_pattern_id, rel.model_dump_json(), rel.created_at),
            )
        self._conn.commit()

    def list_relationships(self, pattern_id: str) -> list[PatternRelationship]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT payload_json::text FROM upi_relationships WHERE source_pattern_id = %s OR target_pattern_id = %s ORDER BY created_at ASC",
                (pattern_id, pattern_id),
            )
            return [PatternRelationship.model_validate_json(r[0]) for r in cur.fetchall()]

    def save_pack(self, pack: PatternPack) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO upi_pattern_packs (pack_id, version, payload_json, created_at)
                VALUES (%s, %s, %s::jsonb, %s)
                ON CONFLICT (pack_id, version) DO UPDATE SET payload_json = EXCLUDED.payload_json
                """,
                (pack.pack_id, pack.version, pack.model_dump_json(), pack.created_at),
            )
        self._conn.commit()

    def get_pack(self, pack_id: str, version: str | None = None) -> PatternPack | None:
        with self._conn.cursor() as cur:
            if version:
                cur.execute("SELECT payload_json::text FROM upi_pattern_packs WHERE pack_id = %s AND version = %s", (pack_id, version))
            else:
                cur.execute(
                    "SELECT payload_json::text FROM upi_pattern_packs WHERE pack_id = %s ORDER BY created_at DESC LIMIT 1",
                    (pack_id,),
                )
            row = cur.fetchone()
            return PatternPack.model_validate_json(row[0]) if row else None

    def list_packs(self) -> list[PatternPack]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT payload_json::text FROM upi_pattern_packs ORDER BY created_at DESC")
            return [PatternPack.model_validate_json(r[0]) for r in cur.fetchall()]

    def append_audit_log(self, actor: str, action: str, target_id: str, details: dict[str, Any]) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO upi_audit_logs (actor, action, target_id, details_json) VALUES (%s, %s, %s, %s::jsonb)",
                (actor, action, target_id, json.dumps(details, default=str)),
            )
        self._conn.commit()

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT timestamp, actor, action, target_id, details_json::text FROM upi_audit_logs ORDER BY id DESC LIMIT %s",
                (limit,),
            )
            return [
                {
                    "timestamp": r[0].isoformat() if hasattr(r[0], "isoformat") else str(r[0]),
                    "actor": r[1],
                    "action": r[2],
                    "target_id": r[3],
                    "details": json.loads(r[4]),
                }
                for r in cur.fetchall()
            ]

    def upsert_embedding(self, pattern_id: str, embedding: list[float]) -> None:
        """Store a pgvector embedding when `enable_pgvector=True`."""
        if not self._enable_pgvector:
            raise RuntimeError("pgvector is not enabled on this PostgreSQLStorageBackend.")
        vec_literal = "[" + ",".join(str(float(x)) for x in embedding) + "]"
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO upi_pattern_vectors (pattern_id, embedding)
                VALUES (%s, %s::vector)
                ON CONFLICT (pattern_id) DO UPDATE SET embedding = EXCLUDED.embedding
                """,
                (pattern_id, vec_literal),
            )
        self._conn.commit()

    def search_by_embedding(self, query_embedding: list[float], limit: int = 10) -> list[tuple[str, float]]:
        """Query nearest patterns using pgvector cosine distance (<=>)."""
        if not self._enable_pgvector:
            raise RuntimeError("pgvector is not enabled on this PostgreSQLStorageBackend.")
        vec_literal = "[" + ",".join(str(float(x)) for x in query_embedding) + "]"
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT pattern_id, 1.0 - (embedding <=> %s::vector) AS similarity
                FROM upi_pattern_vectors
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s
                """,
                (vec_literal, vec_literal, limit),
            )
            return [(r[0], float(r[1])) for r in cur.fetchall()]
