"""SQLite-backed Experiment Provenance, Dataset-to-Pattern-to-Model Lineage, and Deterministic Replay."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import platform
import sqlite3
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    return datetime.now(UTC)


def capture_runtime_environment() -> dict[str, str]:
    """Capture installed library versions for reproducible experiment provenance."""
    pkgs = ("veripattern", "numpy", "scipy", "pandas", "scikit-learn", "pydantic", "xgboost", "lightgbm", "torch")
    out: dict[str, str] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


def compute_code_fingerprint(obj: Any = None) -> str:
    """Compute SHA-256 fingerprint of caller callable/file or VeriPattern core version."""
    h = hashlib.sha256()
    if obj is not None:
        try:
            src = inspect.getsource(obj)
            h.update(src.encode("utf-8"))
            return h.hexdigest()
        except (OSError, TypeError):
            h.update(repr(obj).encode("utf-8"))
            return h.hexdigest()
    from veripattern._version import __version__

    h.update(f"veripattern=={__version__}".encode())
    return h.hexdigest()


class ExperimentRecord(BaseModel):
    """Immutable-snapshot experiment record separating Model artifacts from Verified Pattern knowledge."""

    experiment_id: str = Field(default_factory=lambda: f"VP-EXP-{uuid4().hex[:12].upper()}")
    name: str = "veripattern-experiment"
    created_at: datetime = Field(default_factory=_utc_now)
    dataset_id: str
    dataset_hash: str
    replication_dataset_hash: str | None = None
    holdout_dataset_hash: str | None = None
    holdout_metric_value: float | None = None
    domain: str = "general"
    modality: str = "tabular"
    task_type: str = "classification"
    target_column: str | None = None
    timestamp_column: str | None = None
    cv_strategy: str = "auto"
    metric_name: str = "auto"
    seed: int = 42
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    package_versions: dict[str, str] = Field(default_factory=capture_runtime_environment)
    python_version: str = Field(default_factory=lambda: sys.version.split()[0])
    platform_info: str = Field(default_factory=platform.platform)
    code_sha256: str = Field(default_factory=compute_code_fingerprint)
    discovered_pattern_ids: list[str] = Field(default_factory=list)
    verified_pattern_ids: list[str] = Field(default_factory=list)
    model_artifact_ref: str | None = None  # Kept strictly separate from Verified Pattern IDs
    leakage_passed: bool = True
    transfer_verdict: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    evidence_status: Literal["fresh", "stale", "revalidation_required"] = "fresh"
    stale_reasons: list[str] = Field(default_factory=list)
    parent_experiment_id: str | None = None
    config_payload: dict[str, Any] = Field(default_factory=dict)


class ExperimentRegistry:
    """Thread-safe local-first SQLite registry for experiment provenance, lineage, and replay."""

    def __init__(self, db_path: str | Path = "veripattern_experiments.db") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        self._initialize()

    def _initialize(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vp_experiments (
                    experiment_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    holdout_dataset_hash TEXT,
                    evidence_status TEXT NOT NULL,
                    parent_experiment_id TEXT,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(vp_experiments);").fetchall()}
            if "holdout_dataset_hash" not in cols:
                self._conn.execute("ALTER TABLE vp_experiments ADD COLUMN holdout_dataset_hash TEXT;")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vp_exp_domain ON vp_experiments(domain, created_at DESC);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vp_exp_holdout ON vp_experiments(holdout_dataset_hash, created_at DESC);"
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def log_experiment(self, record: ExperimentRecord) -> str:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO vp_experiments (
                    experiment_id, name, domain, dataset_hash, holdout_dataset_hash, evidence_status, parent_experiment_id, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record.experiment_id,
                    record.name,
                    record.domain,
                    record.dataset_hash,
                    record.holdout_dataset_hash,
                    record.evidence_status,
                    record.parent_experiment_id,
                    record.created_at.isoformat(),
                    record.model_dump_json(),
                ),
            )
        return record.experiment_id

    def get_experiment(self, experiment_id: str) -> ExperimentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM vp_experiments WHERE experiment_id = ?;",
                (experiment_id,),
            ).fetchone()
        return ExperimentRecord.model_validate_json(row[0]) if row else None

    def list_experiments(
        self,
        *,
        domain: str | None = None,
        only_stale: bool = False,
        limit: int = 100,
    ) -> list[ExperimentRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if domain:
            clauses.append("domain = ?")
            params.append(domain)
        if only_stale:
            clauses.append("evidence_status != 'fresh'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT payload_json FROM vp_experiments {where} ORDER BY created_at DESC LIMIT ?;"  # nosec B608
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [ExperimentRecord.model_validate_json(r[0]) for r in rows]

    def detect_stale_evidence(
        self,
        experiment_id: str,
        *,
        current_dataset_hash: str | None = None,
        drift_detected: bool = False,
        new_code_sha256: str | None = None,
    ) -> list[str]:
        """Flag stale or invalid prior experiment evidence and persist revalidation triggers."""
        rec = self.get_experiment(experiment_id)
        if rec is None:
            raise KeyError(f"Experiment not found: {experiment_id}")

        reasons: list[str] = list(rec.stale_reasons)
        if current_dataset_hash and current_dataset_hash != rec.dataset_hash:
            reason = f"dataset_hash_changed:{rec.dataset_hash[:12]}->{current_dataset_hash[:12]}"
            if reason not in reasons:
                reasons.append(reason)
        if drift_detected and "data_or_outcome_drift_detected" not in reasons:
            reasons.append("data_or_outcome_drift_detected")
        if new_code_sha256 and new_code_sha256 != rec.code_sha256:
            reason = f"code_fingerprint_changed:{rec.code_sha256[:12]}->{new_code_sha256[:12]}"
            if reason not in reasons:
                reasons.append(reason)

        if reasons:
            updated = rec.model_copy(
                update={
                    "evidence_status": "revalidation_required",
                    "stale_reasons": reasons,
                }
            )
            self.log_experiment(updated)
        return reasons

    def get_holdout_reuse_report(
        self,
        holdout_dataset_hash: str,
        *,
        warn_limit: int = 2,
        fail_limit: int = 5,
    ) -> dict[str, Any]:
        """Count how many logged experiments evaluated the same untouched holdout hash and detect tuning on holdout."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT experiment_id, name, created_at, payload_json FROM vp_experiments WHERE holdout_dataset_hash = ? ORDER BY created_at ASC;",
                (holdout_dataset_hash,),
            ).fetchall()
        records = [ExperimentRecord.model_validate_json(r[3]) for r in rows]
        count = len(records)
        metrics_seq = [r.holdout_metric_value for r in records if r.holdout_metric_value is not None]
        unique_configs = len({stable_config_hash(r.config_payload) for r in records}) if records else 0
        tuning_suspected = bool(
            count >= warn_limit
            and len(metrics_seq) >= 2
            and max(metrics_seq) > min(metrics_seq) + 1e-6
            and unique_configs >= 2
        )
        status = "fail" if count >= fail_limit else ("warn" if count >= warn_limit else "pass")
        return {
            "holdout_dataset_hash": holdout_dataset_hash,
            "reuse_count": count,
            "unique_configurations": unique_configs,
            "status": status,
            "tuning_on_holdout_suspected": tuning_suspected,
            "experiment_ids": [r.experiment_id for r in records],
            "holdout_metrics_history": metrics_seq,
        }

    def get_lineage(self, experiment_id: str) -> dict[str, Any]:
        """Return explicit Dataset -> Pattern -> Model -> Parent Replay lineage graph."""
        rec = self.get_experiment(experiment_id)
        if rec is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        with self._lock:
            children = self._conn.execute(
                "SELECT experiment_id FROM vp_experiments WHERE parent_experiment_id = ? ORDER BY created_at ASC;",
                (experiment_id,),
            ).fetchall()
        return {
            "experiment_id": rec.experiment_id,
            "parent_experiment_id": rec.parent_experiment_id,
            "child_replays": [r[0] for r in children],
            "dataset_lineage": {
                "dataset_id": rec.dataset_id,
                "dataset_hash": rec.dataset_hash,
                "replication_dataset_hash": rec.replication_dataset_hash,
            },
            "knowledge_artifacts": {
                "discovered_pattern_ids": rec.discovered_pattern_ids,
                "verified_pattern_ids": rec.verified_pattern_ids,
            },
            "model_artifact_ref": rec.model_artifact_ref,
            "evidence_status": rec.evidence_status,
            "stale_reasons": rec.stale_reasons,
            "environment": {
                "python_version": rec.python_version,
                "code_sha256": rec.code_sha256,
                "package_versions": rec.package_versions,
            },
        }

    def replay(
        self,
        experiment_id: str,
        data: Any,
        *,
        seed_override: int | None = None,
        estimator: Any = None,
    ) -> dict[str, Any]:
        """Re-execute a stored experiment deterministically and compute metric delta vs. parent run."""
        rec = self.get_experiment(experiment_id)
        if rec is None:
            raise KeyError(f"Experiment not found: {experiment_id}")
        from veripattern.analyze import analyze

        cfg = dict(rec.config_payload)
        seed = seed_override if seed_override is not None else rec.seed
        report = analyze(
            data,
            target=cfg.get("target") or rec.target_column,
            task=cfg.get("task", rec.task_type),
            timestamp=cfg.get("timestamp") or rec.timestamp_column,
            validation=cfg.get("validation", rec.cv_strategy),
            forecast_horizon=cfg.get("forecast_horizon"),
            horizon_unit=cfg.get("horizon_unit", "rows"),
            categorical_strategy=cfg.get("categorical_strategy", "auto"),
            metric=cfg.get("metric", rec.metric_name),
            domain=rec.domain,
            estimator=estimator,
            registry=self,
            experiment_name=f"{rec.name} (replay)",
            parent_experiment_id=rec.experiment_id,
            n_splits=int(cfg.get("n_splits", 5)),
            seed=seed,
        )
        new_exp = self.get_experiment(report.experiment_id) if report.experiment_id else None
        metric_deltas: dict[str, float] = {}
        if new_exp is not None:
            for k, old_val in rec.metrics.items():
                if k in new_exp.metrics:
                    metric_deltas[k] = round(float(new_exp.metrics[k] - old_val), 6)
        return {
            "parent_experiment_id": rec.experiment_id,
            "replay_experiment_id": report.experiment_id,
            "exact_metric_match": all(abs(v) < 1e-8 for v in metric_deltas.values()),
            "metric_deltas": metric_deltas,
            "report": report,
        }


def stable_config_hash(config: dict[str, Any]) -> str:
    """Compute canonical hash over experiment configuration dictionary."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def compute_holdout_hash(df: Any) -> str:
    """Compute canonical SHA-256 fingerprint over a holdout feature DataFrame regardless of column order."""
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        return hashlib.sha256(repr(df).encode("utf-8")).hexdigest()
    cols = sorted(df.columns)
    ordered = df[cols]
    row_hashes = pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes()
    col_sig = "|".join(map(str, cols)).encode("utf-8")
    return hashlib.sha256(col_sig + b"::" + row_hashes).hexdigest()
