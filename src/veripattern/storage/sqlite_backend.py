"""SQLite storage backend for local-first standalone operation."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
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


class SQLiteStorageBackend(StorageBackend):
    """Persistent SQLite repository supporting all 9 UPI entities and audit logs."""

    def __init__(self, db_path: str | Path = ":memory:", *, encryption_key: str | None = None) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        if encryption_key:
            try:
                import sqlcipher3  # type: ignore

                self._conn = sqlcipher3.connect(self.db_path, check_same_thread=False)
                # Bind key cleanly via quote-escaped pragma
                safe_key = encryption_key.replace("'", "''")
                self._conn.execute(f"PRAGMA key = '{safe_key}';")
            except ImportError as exc:
                raise ImportError(
                    "SQLite encryption at rest requires 'sqlcipher3'. "
                    "Install sqlcipher3 or omit encryption_key for standard SQLite."
                ) from exc
        else:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        self.initialize()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def initialize(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS patterns (
                pattern_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                pattern_family TEXT NOT NULL,
                pattern_type TEXT NOT NULL,
                version TEXT NOT NULL,
                domain TEXT NOT NULL,
                modality TEXT NOT NULL,
                verification_state TEXT NOT NULL,
                visibility TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                deprecated INTEGER NOT NULL DEFAULT 0,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_patterns_domain ON patterns(domain);
            CREATE INDEX IF NOT EXISTS idx_patterns_modality ON patterns(modality);
            CREATE INDEX IF NOT EXISTS idx_patterns_family ON patterns(pattern_family);
            CREATE INDEX IF NOT EXISTS idx_patterns_verif ON patterns(verification_state);

            CREATE TABLE IF NOT EXISTS pattern_versions (
                version_id TEXT PRIMARY KEY,
                pattern_id TEXT NOT NULL,
                version TEXT NOT NULL,
                parent_version TEXT,
                operation TEXT NOT NULL,
                rationale TEXT NOT NULL,
                snapshot_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                created_by TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_versions_pattern ON pattern_versions(pattern_id);

            CREATE TABLE IF NOT EXISTS pattern_occurrences (
                occurrence_id TEXT PRIMARY KEY,
                pattern_id TEXT NOT NULL,
                pattern_version TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                match_score REAL NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_occ_pattern ON pattern_occurrences(pattern_id);
            CREATE INDEX IF NOT EXISTS idx_occ_dataset ON pattern_occurrences(dataset_id);

            CREATE TABLE IF NOT EXISTS evidence_bundles (
                evidence_id TEXT PRIMARY KEY,
                pattern_id TEXT NOT NULL,
                polarity TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_evi_pattern ON evidence_bundles(pattern_id);

            CREATE TABLE IF NOT EXISTS evaluations (
                evaluation_id TEXT PRIMARY KEY,
                pattern_id TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                is_eligible INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_eval_pattern ON evaluations(pattern_id);

            CREATE TABLE IF NOT EXISTS applicability_profiles (
                pattern_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS detectors (
                detector_id TEXT PRIMARY KEY,
                algorithm_id TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS relationships (
                relationship_id TEXT PRIMARY KEY,
                source_pattern_id TEXT NOT NULL,
                target_pattern_id TEXT NOT NULL,
                relationship_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_rel_src ON relationships(source_pattern_id);
            CREATE INDEX IF NOT EXISTS idx_rel_tgt ON relationships(target_pattern_id);

            CREATE TABLE IF NOT EXISTS pattern_packs (
                pack_id TEXT NOT NULL,
                version TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (pack_id, version)
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                target_id TEXT NOT NULL,
                details_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def save_pattern(self, pattern: PatternDefinition, operation: str = "create", rationale: str = "") -> None:
        existing = self.get_pattern(pattern.pattern_id)
        parent_ver = existing.version if existing else None
        payload = pattern.model_dump_json()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO patterns (
                    pattern_id, name, pattern_family, pattern_type, version,
                    domain, modality, verification_state, visibility, tenant_id,
                    deprecated, payload_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pattern_id) DO UPDATE SET
                    name=excluded.name,
                    pattern_family=excluded.pattern_family,
                    pattern_type=excluded.pattern_type,
                    version=excluded.version,
                    domain=excluded.domain,
                    modality=excluded.modality,
                    verification_state=excluded.verification_state,
                    visibility=excluded.visibility,
                    tenant_id=excluded.tenant_id,
                    deprecated=excluded.deprecated,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (
                    pattern.pattern_id,
                    pattern.name,
                    pattern.pattern_family.value,
                    pattern.pattern_type,
                    pattern.version,
                    pattern.context.domain,
                    pattern.context.modality.value,
                    pattern.lifecycle.verification_state.value,
                    pattern.visibility.value,
                    pattern.tenant_id,
                    1 if pattern.lifecycle.deprecated else 0,
                    payload,
                    pattern.created_at.isoformat(),
                    pattern.updated_at.isoformat(),
                ),
            )
            ver = PatternVersion(
                pattern_id=pattern.pattern_id,
                version=pattern.version,
                parent_version=parent_ver,
                operation=operation if not existing else ("update" if operation == "create" else operation),
                rationale=rationale or f"Pattern {operation}",
                snapshot=pattern.model_dump(mode="json"),
                created_by=pattern.contributor,
            )
            self._conn.execute(
                """
                INSERT INTO pattern_versions (
                    version_id, pattern_id, version, parent_version, operation,
                    rationale, snapshot_json, created_at, created_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ver.version_id,
                    ver.pattern_id,
                    ver.version,
                    ver.parent_version,
                    ver.operation,
                    ver.rationale,
                    json.dumps(ver.snapshot),
                    ver.created_at.isoformat(),
                    ver.created_by,
                ),
            )

    def get_pattern(self, pattern_id: str) -> PatternDefinition | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM patterns WHERE pattern_id = ?", (pattern_id,)
            ).fetchone()
        if not row:
            return None
        return PatternDefinition.model_validate_json(row["payload_json"])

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
        sql = """
            SELECT payload_json FROM patterns
            WHERE (? = 1 OR deprecated = 0)
              AND (? IS NULL OR domain = ?)
              AND (? IS NULL OR modality = ?)
              AND (? IS NULL OR pattern_family = ?)
              AND (? IS NULL OR verification_state = ?)
              AND (? IS NULL OR visibility = ?)
              AND (? IS NULL OR tenant_id = ?)
              AND (? IS NULL OR visibility = 'public' OR tenant_id = ?)
              AND (? IS NULL OR name LIKE ? OR payload_json LIKE ?)
            ORDER BY updated_at DESC LIMIT ? OFFSET ?
        """
        params = [
            1 if include_archived else 0,
            domain, domain,
            modality, modality,
            pattern_family, pattern_family,
            verification_state, verification_state,
            visibility, visibility,
            tenant_id, tenant_id,
            viewer_tenant_id, viewer_tenant_id,
            like, like, like,
            limit, offset,
        ]
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [PatternDefinition.model_validate_json(r["payload_json"]) for r in rows]

    def search_patterns_ranked(
        self,
        query: str,
        *,
        domain: str | None = None,
        modality: str | None = None,
        viewer_tenant_id: str | None = None,
        limit: int = 20,
    ) -> list[tuple[PatternDefinition, float]]:
        """Database-side pre-filtered lexical search with tenant isolation BEFORE ranking & LIMIT."""
        import re

        terms = [t.lower() for t in re.findall(r"[a-zA-Z0-9_]{2,}", query)]
        if not terms:
            pats = self.list_patterns(domain=domain, modality=modality, viewer_tenant_id=viewer_tenant_id, limit=limit)
            return [(p, 0.5) for p in pats]

        sql_terms = sorted(dict.fromkeys(terms), key=len, reverse=True)[:6]
        sql = """
            SELECT payload_json FROM patterns
            WHERE deprecated = 0
              AND (? IS NULL OR domain = ?)
              AND (? IS NULL OR modality = ?)
              AND (? IS NULL OR visibility = 'public' OR tenant_id = ?)
              AND (
                   (? IS NOT NULL AND (LOWER(name) LIKE ? OR LOWER(payload_json) LIKE ?))
                OR (? IS NOT NULL AND (LOWER(name) LIKE ? OR LOWER(payload_json) LIKE ?))
                OR (? IS NOT NULL AND (LOWER(name) LIKE ? OR LOWER(payload_json) LIKE ?))
                OR (? IS NOT NULL AND (LOWER(name) LIKE ? OR LOWER(payload_json) LIKE ?))
                OR (? IS NOT NULL AND (LOWER(name) LIKE ? OR LOWER(payload_json) LIKE ?))
                OR (? IS NOT NULL AND (LOWER(name) LIKE ? OR LOWER(payload_json) LIKE ?))
              )
            LIMIT ?
        """
        params: list[Any] = [domain, domain, modality, modality, viewer_tenant_id, viewer_tenant_id]
        for idx in range(6):
            if idx < len(sql_terms):
                pat = f"%{sql_terms[idx]}%"
                params.extend([pat, pat, pat])
            else:
                params.extend([None, None, None])
        params.append(max(limit * 10, 200))

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        scored: list[tuple[PatternDefinition, float]] = []
        for r in rows:
            p = PatternDefinition.model_validate_json(r["payload_json"])
            hay_name = p.name.lower()
            hay_body = f"{p.description} {p.pattern_type} {' '.join(p.tags)} {p.context.domain}".lower()
            hits = 0.0
            for t in terms:
                if t in hay_name:
                    hits += 2.0
                elif t in hay_body:
                    hits += 1.0
            max_possible = 2.0 * len(terms)
            score = round(min(1.0, hits / max(1e-6, max_possible)), 4)
            if score > 0:
                scored.append((p, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    def archive_pattern(self, pattern_id: str, reason: str = "") -> bool:
        with self._lock:
            pattern = self.get_pattern(pattern_id)
            if not pattern:
                return False
            pattern.lifecycle.deprecated = True
            pattern.lifecycle.deprecation_reason = reason or "archived"
            pattern.updated_at = datetime.now(UTC)
            self.save_pattern(pattern, operation="retire", rationale=reason or "archived")
            return True

    def list_versions(self, pattern_id: str) -> list[PatternVersion]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM pattern_versions WHERE pattern_id = ? ORDER BY created_at ASC",
                (pattern_id,),
            ).fetchall()
        return [
            PatternVersion(
                version_id=r["version_id"],
                pattern_id=r["pattern_id"],
                version=r["version"],
                parent_version=r["parent_version"],
                operation=r["operation"],
                rationale=r["rationale"],
                snapshot=json.loads(r["snapshot_json"]),
                created_at=datetime.fromisoformat(r["created_at"]),
                created_by=r["created_by"],
            )
            for r in rows
        ]

    def add_occurrences(self, occurrences: list[PatternOccurrence]) -> int:
        if not occurrences:
            return 0
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO pattern_occurrences (
                    occurrence_id, pattern_id, pattern_version, dataset_id,
                    observed_at, match_score, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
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
                rows = self._conn.execute(
                    "SELECT payload_json FROM pattern_occurrences WHERE pattern_id = ? AND dataset_id = ? LIMIT ? OFFSET ?",
                    (pattern_id, dataset_id, limit, offset),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload_json FROM pattern_occurrences WHERE pattern_id = ? LIMIT ? OFFSET ?",
                    (pattern_id, limit, offset),
                ).fetchall()
        return [PatternOccurrence.model_validate_json(r["payload_json"]) for r in rows]

    def count_occurrences(self, pattern_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM pattern_occurrences WHERE pattern_id = ?", (pattern_id,)
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def add_evidence(self, evidence: EvidenceBundle) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO evidence_bundles (
                    evidence_id, pattern_id, polarity, dataset_id, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    evidence.evidence_id,
                    evidence.pattern_id,
                    evidence.polarity.value,
                    evidence.dataset_id,
                    evidence.model_dump_json(),
                    evidence.created_at.isoformat(),
                ),
            )

    def list_evidence(self, pattern_id: str) -> list[EvidenceBundle]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM evidence_bundles WHERE pattern_id = ? ORDER BY created_at ASC",
                (pattern_id,),
            ).fetchall()
        return [EvidenceBundle.model_validate_json(r["payload_json"]) for r in rows]

    def add_evaluation(self, evaluation: EvaluationRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO evaluations (
                    evaluation_id, pattern_id, dataset_id, is_eligible, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    evaluation.evaluation_id,
                    evaluation.pattern_id,
                    evaluation.dataset_id,
                    1 if evaluation.is_eligible else 0,
                    evaluation.model_dump_json(),
                    evaluation.created_at.isoformat(),
                ),
            )

    def list_evaluations(self, pattern_id: str) -> list[EvaluationRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM evaluations WHERE pattern_id = ? ORDER BY created_at ASC",
                (pattern_id,),
            ).fetchall()
        return [EvaluationRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_applicability(self, profile: ApplicabilityProfile) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO applicability_profiles (pattern_id, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(pattern_id) DO UPDATE SET
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (profile.pattern_id, profile.model_dump_json(), profile.updated_at.isoformat()),
            )

    def get_applicability(self, pattern_id: str) -> ApplicabilityProfile | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM applicability_profiles WHERE pattern_id = ?", (pattern_id,)
            ).fetchone()
        return ApplicabilityProfile.model_validate_json(row["payload_json"]) if row else None

    def save_detector(self, detector: DetectorImplementation) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO detectors (detector_id, algorithm_id, payload_json)
                VALUES (?, ?, ?)
                ON CONFLICT(detector_id) DO UPDATE SET payload_json=excluded.payload_json
                """,
                (detector.detector_id, detector.algorithm_id, detector.model_dump_json()),
            )

    def get_detector(self, detector_id: str) -> DetectorImplementation | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM detectors WHERE detector_id = ?", (detector_id,)
            ).fetchone()
        return DetectorImplementation.model_validate_json(row["payload_json"]) if row else None

    def add_relationship(self, rel: PatternRelationship) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO relationships (
                    relationship_id, source_pattern_id, target_pattern_id,
                    relationship_type, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    rel.relationship_id,
                    rel.source_pattern_id,
                    rel.target_pattern_id,
                    rel.relationship_type.value,
                    rel.model_dump_json(),
                    rel.created_at.isoformat(),
                ),
            )

    def list_relationships(self, pattern_id: str) -> list[PatternRelationship]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT payload_json FROM relationships
                WHERE source_pattern_id = ? OR target_pattern_id = ?
                ORDER BY created_at ASC
                """,
                (pattern_id, pattern_id),
            ).fetchall()
        return [PatternRelationship.model_validate_json(r["payload_json"]) for r in rows]

    def save_pack(self, pack: PatternPack) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO pattern_packs (pack_id, version, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(pack_id, version) DO UPDATE SET payload_json=excluded.payload_json
                """,
                (pack.pack_id, pack.version, pack.model_dump_json(), pack.created_at.isoformat()),
            )

    def get_pack(self, pack_id: str, version: str | None = None) -> PatternPack | None:
        with self._lock:
            if version:
                row = self._conn.execute(
                    "SELECT payload_json FROM pattern_packs WHERE pack_id = ? AND version = ?",
                    (pack_id, version),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT payload_json FROM pattern_packs WHERE pack_id = ? ORDER BY created_at DESC LIMIT 1",
                    (pack_id,),
                ).fetchone()
        return PatternPack.model_validate_json(row["payload_json"]) if row else None

    def list_packs(self) -> list[PatternPack]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM pattern_packs ORDER BY created_at DESC"
            ).fetchall()
        return [PatternPack.model_validate_json(r["payload_json"]) for r in rows]

    def append_audit_log(self, actor: str, action: str, target_id: str, details: dict[str, Any]) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO audit_logs (timestamp, actor, action, target_id, details_json) VALUES (?, ?, ?, ?, ?)",
                (now, actor, action, target_id, json.dumps(details, default=str)),
            )

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT timestamp, actor, action, target_id, details_json FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "timestamp": r["timestamp"],
                "actor": r["actor"],
                "action": r["action"],
                "target_id": r["target_id"],
                "details": json.loads(r["details_json"]),
            }
            for r in rows
        ]
