"""Universal Data Ingestion Engine with causal time-series preprocessing, timestamp preservation, and keyed HMAC overlap fingerprints."""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
import secrets
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from veripattern.core.models import Modality
from veripattern.core.serialization import canonical_json_hash
from veripattern.privacy.policy import redact_sensitive_text, scan_text_for_sensitive_data


def redact_pii_text(text: str) -> str:
    """Redact common PII and credential patterns from text."""
    return redact_sensitive_text(text)


class DataQualityReport(BaseModel):
    """Data quality & missingness assessment produced during ingestion."""

    sample_count: int = 0
    feature_count: int = 0
    missing_values: int = 0
    missing_ratio: float = 0.0
    duplicate_rows: int = 0
    detected_types: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class DatasetBundle(BaseModel):
    """Normalized, versioned, provenance-tracked dataset container."""

    model_config = {"arbitrary_types_allowed": True}

    dataset_id: str
    dataset_version: str = "1.0.0"
    dataset_hash: str
    modality: Modality
    domain: str = "general"
    source_id: str = ""
    source_uri: str = "memory"
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    pii_redacted: bool = False
    sensitive_findings: list[str] = Field(default_factory=list)
    quality: DataQualityReport = Field(default_factory=DataQualityReport)
    schema_info: dict[str, Any] = Field(default_factory=dict)
    timestamps: list[str] = Field(default_factory=list)
    timezone: str | None = None
    timestamps_monotonic: bool = True
    missing_indicators: Any = None
    row_fingerprints: list[str] = Field(default_factory=list)
    fingerprint_method: str = "none"
    fingerprint_key_id: str = "none"
    fingerprint_key_scope: str = "ephemeral"
    fingerprint_bits: int = 256
    fingerprint_coverage: float = 0.0
    target_column: str | None = None
    feature_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)
    forecast_horizon: int = 0
    target_data: Any = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    data: Any = None


class FingerprintKeyring:
    """Manages keyed HMAC-SHA256 fingerprint keys, scopes, and explicit key rotation."""

    def __init__(
        self,
        initial_key: bytes | None = None,
        *,
        key_id: str | None = None,
        scope: str | None = None,
    ) -> None:
        self._keys: dict[str, tuple[bytes, str]] = {}
        self._revoked_or_retired: dict[str, str] = {}
        raw_key = initial_key or secrets.token_bytes(32)
        auto_scope = scope or ("shared" if initial_key is not None else "process_local")
        kid = key_id or self._derive_key_id(raw_key, auto_scope)
        self._active_key_id = kid
        self._keys[kid] = (raw_key, auto_scope)

    @staticmethod
    def _derive_key_id(key: bytes, scope: str) -> str:
        prefix = "hmac-loc" if scope == "process_local" else "hmac-sha256"
        return f"{prefix}-{hashlib.sha256(key).hexdigest()[:12]}"

    @property
    def active_key_id(self) -> str:
        return self._active_key_id

    @property
    def active_key(self) -> bytes:
        return self._keys[self._active_key_id][0]

    @property
    def active_scope(self) -> str:
        return self._keys[self._active_key_id][1]

    def register_key(self, key: bytes, *, key_id: str | None = None, scope: str = "shared") -> str:
        kid = key_id or self._derive_key_id(key, scope)
        self._keys[kid] = (key, scope)
        return kid

    def rotate_key(
        self,
        new_key: bytes | None = None,
        *,
        new_key_id: str | None = None,
        scope: str | None = None,
    ) -> str:
        old_kid = self._active_key_id
        _, old_scope = self._keys[old_kid]
        self._revoked_or_retired[old_kid] = "rotated"
        raw = new_key or secrets.token_bytes(32)
        eff_scope = scope or old_scope
        kid = new_key_id or self._derive_key_id(raw, eff_scope)
        self._keys[kid] = (raw, eff_scope)
        self._active_key_id = kid
        return kid

    def get_key(self, key_id: str) -> tuple[bytes, str] | None:
        return self._keys.get(key_id)


class UniversalIngestionEngine:
    """Ingests files, in-memory objects, or streams across modalities with causal-safe & target-isolated preprocessing."""

    def __init__(
        self,
        fingerprint_key: bytes | None = None,
        *,
        fingerprint_key_id: str | None = None,
        fingerprint_key_scope: str | None = None,
        keyring: FingerprintKeyring | None = None,
    ) -> None:
        self.keyring = keyring or FingerprintKeyring(
            fingerprint_key,
            key_id=fingerprint_key_id,
            scope=fingerprint_key_scope,
        )
        self._fingerprint_key = self.keyring.active_key

    def rotate_fingerprint_key(
        self,
        new_key: bytes | None = None,
        *,
        new_key_id: str | None = None,
        scope: str | None = None,
    ) -> str:
        kid = self.keyring.rotate_key(new_key, new_key_id=new_key_id, scope=scope)
        self._fingerprint_key = self.keyring.active_key
        return kid

    def ingest(
        self,
        source: Any,
        *,
        modality: Modality | str = Modality.TABULAR,
        domain: str = "general",
        dataset_id: str | None = None,
        dataset_version: str = "1.0.0",
        source_id: str = "",
        missing_strategy: str | None = None,
        evaluation_mode: bool = False,
        timestamp_column: str | None = None,
        order_policy: Literal["preserve", "sort", "reject"] = "preserve",
        redact_pii: bool = False,
        target_column: str | None = None,
        exclude_columns: list[str] | None = None,
        forecast_horizon: int = 0,
        include_target_in_features: bool = False,
        fingerprint_key: bytes | None = None,
        fingerprint_key_id: str | None = None,
        fingerprint_key_scope: str | None = None,
        compute_fingerprints: bool = True,
    ) -> DatasetBundle:
        mod = Modality(modality) if isinstance(modality, str) else modality
        if missing_strategy is not None:
            eff_missing = missing_strategy
        elif mod in (Modality.TIME_SERIES, Modality.SENSOR, Modality.AUDIO):
            eff_missing = "forward_only"
        elif evaluation_mode:
            eff_missing = "preserve"
        else:
            eff_missing = "drop_or_impute"

        source_uri = "memory"
        raw = source

        if isinstance(source, (str, Path)):
            p = Path(source)
            if p.exists() and p.is_file():
                source_uri = str(p.resolve())
                raw = self._load_file(p, mod)
            elif mod in (Modality.TEXT, Modality.DOCUMENT, Modality.CODE, Modality.LOGS):
                raw = str(source)
            else:
                raise FileNotFoundError(f"Ingestion source file not found: {source}")

        normalized, quality, schema_info, ts_meta = self._normalize(
            raw,
            mod,
            missing_strategy=eff_missing,
            redact_pii=redact_pii,
            target_column=target_column,
            exclude_columns=exclude_columns,
            forecast_horizon=forecast_horizon,
            include_target_in_features=include_target_in_features,
            timestamp_column=timestamp_column,
            order_policy=order_policy,
        )
        ds_hash = self._compute_hash(normalized, mod)

        if fingerprint_key is not None:
            hmac_key = fingerprint_key
            key_scope = fingerprint_key_scope or "shared"
            key_id = fingerprint_key_id or FingerprintKeyring._derive_key_id(fingerprint_key, key_scope)
        elif fingerprint_key_id is not None and self.keyring.get_key(fingerprint_key_id) is not None:
            hmac_key, registered_scope = self.keyring.get_key(fingerprint_key_id)  # type: ignore[misc]
            key_id = fingerprint_key_id
            key_scope = fingerprint_key_scope or registered_scope
        else:
            hmac_key = self.keyring.active_key
            key_id = self.keyring.active_key_id
            key_scope = fingerprint_key_scope or self.keyring.active_scope

        if compute_fingerprints:
            row_fps, fp_method, fp_cov = self._compute_row_fingerprints(normalized, mod, hmac_key)
        else:
            row_fps, fp_method, fp_cov = [], "disabled", 0.0
        ds_id = dataset_id or f"ds-{mod.value}-{ds_hash[:10]}"

        sensitive_hits: list[str] = []
        if isinstance(normalized, list) and normalized and isinstance(normalized[0], str):
            sensitive_hits = scan_text_for_sensitive_data("\n".join(normalized[:200]))

        return DatasetBundle(
            dataset_id=ds_id,
            dataset_version=dataset_version,
            dataset_hash=ds_hash,
            modality=mod,
            domain=domain,
            source_id=source_id,
            source_uri=source_uri,
            pii_redacted=redact_pii,
            sensitive_findings=sensitive_hits,
            quality=quality,
            schema_info=schema_info,
            timestamps=ts_meta.get("timestamps", []),
            timezone=ts_meta.get("timezone"),
            timestamps_monotonic=bool(ts_meta.get("timestamps_monotonic", True)),
            missing_indicators=ts_meta.get("missing_indicators"),
            row_fingerprints=row_fps,
            fingerprint_method=fp_method,
            fingerprint_key_id=key_id if fp_method != "none" else "none",
            fingerprint_key_scope=key_scope if fp_method != "none" else "none",
            fingerprint_bits=256 if fp_method != "none" else 0,
            fingerprint_coverage=fp_cov,
            target_column=target_column,
            feature_columns=list(ts_meta.get("feature_columns", schema_info.get("columns", []))),
            excluded_columns=list(ts_meta.get("excluded_columns", [])),
            forecast_horizon=forecast_horizon,
            target_data=ts_meta.get("target_data"),
            provenance={
                "source_id": source_id,
                "source_uri": source_uri,
                "missing_strategy": eff_missing,
                "evaluation_mode": evaluation_mode,
                "order_policy": order_policy,
                "causal_preprocessing": bool(ts_meta.get("causal_preprocessing", eff_missing != "drop_or_impute" or mod != Modality.TABULAR)),
                "bfill_used": False,
                "fitted_on_full_dataset": bool(ts_meta.get("fitted_on_full_dataset", False)),
                "pii_redacted": redact_pii,
                "target_column": target_column,
                "feature_columns": list(ts_meta.get("feature_columns", schema_info.get("columns", []))),
                "excluded_columns": list(ts_meta.get("excluded_columns", [])),
                "forecast_horizon": forecast_horizon,
                "fingerprint_key_id": key_id if fp_method != "none" else "none",
                "fingerprint_key_scope": key_scope if fp_method != "none" else "none",
            },
            data=normalized,
        )

    def ingest_stream(
        self,
        stream: Iterator[Any],
        *,
        batch_size: int = 100,
        modality: Modality | str = Modality.EVENT_STREAM,
        domain: str = "general",
    ) -> Iterator[DatasetBundle]:
        """Yield DatasetBundles from a streaming iterator in micro-batches."""
        batch: list[Any] = []
        idx = 0
        for item in stream:
            batch.append(item)
            if len(batch) >= batch_size:
                yield self.ingest(batch, modality=modality, domain=domain, dataset_id=f"stream-batch-{idx}")
                batch = []
                idx += 1
        if batch:
            yield self.ingest(batch, modality=modality, domain=domain, dataset_id=f"stream-batch-{idx}")

    @staticmethod
    def _load_file(path: Path, mod: Modality) -> Any:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        if suffix == ".npy":
            return np.load(path, allow_pickle=False)
        if suffix in (".txt", ".log", ".md"):
            return path.read_text(encoding="utf-8")
        if suffix == ".py":
            return path.read_text(encoding="utf-8")
        raise ValueError(f"Unsupported file extension '{suffix}' for modality '{mod.value}'.")

    def _normalize(
        self,
        raw: Any,
        mod: Modality,
        *,
        missing_strategy: str,
        redact_pii: bool,
        target_column: str | None,
        exclude_columns: list[str] | None,
        forecast_horizon: int,
        include_target_in_features: bool,
        timestamp_column: str | None,
        order_policy: str,
    ) -> tuple[Any, DataQualityReport, dict[str, Any], dict[str, Any]]:
        if mod in (Modality.TABULAR, Modality.NUMERICAL):
            return self._normalize_tabular(
                raw,
                missing_strategy,
                redact_pii,
                target_column,
                exclude_columns=exclude_columns,
                include_target_in_features=include_target_in_features,
            )
        if mod in (Modality.TIME_SERIES, Modality.SENSOR, Modality.AUDIO):
            return self._normalize_timeseries(
                raw,
                missing_strategy,
                timestamp_column=timestamp_column,
                order_policy=order_policy,
                target_column=target_column,
                exclude_columns=exclude_columns,
                forecast_horizon=forecast_horizon,
            )
        if mod in (Modality.SEQUENTIAL, Modality.EVENT_STREAM, Modality.LOGS):
            data, q, info = self._normalize_sequences(raw, redact_pii)
            return data, q, info, {}
        if mod == Modality.GRAPH:
            data, q, info = self._normalize_graph(raw)
            return data, q, info, {}
        if mod in (Modality.TEXT, Modality.DOCUMENT):
            data, q, info = self._normalize_text(raw, redact_pii)
            return data, q, info, {}
        if mod == Modality.CODE:
            data, q, info = self._normalize_code(raw)
            return data, q, info, {}
        if mod in (Modality.IMAGE, Modality.VIDEO):
            data, q, info = self._normalize_media_array(raw, mod)
            return data, q, info, {}
        if mod == Modality.SPATIAL:
            data, q, info = self._normalize_spatial(raw)
            return data, q, info, {}
        if mod == Modality.MULTIMODAL:
            data, q, info = self._normalize_multimodal(raw, missing_strategy, redact_pii)
            return data, q, info, {}
        return self._normalize_tabular(
            raw,
            missing_strategy,
            redact_pii,
            target_column,
            exclude_columns=exclude_columns,
            include_target_in_features=include_target_in_features,
        )

    @staticmethod
    def _normalize_tabular(
        raw: Any,
        missing_strategy: str,
        redact_pii: bool,
        target_column: str | None,
        *,
        exclude_columns: list[str] | None = None,
        include_target_in_features: bool = False,
    ) -> tuple[pd.DataFrame, DataQualityReport, dict[str, Any], dict[str, Any]]:
        if isinstance(raw, pd.DataFrame):
            df = raw.copy()
        elif isinstance(raw, np.ndarray):
            arr = np.atleast_2d(raw)
            df = pd.DataFrame(arr, columns=[f"f_{i}" for i in range(arr.shape[1])])
        elif isinstance(raw, (list, dict)):
            df = pd.DataFrame(raw)
        else:
            raise TypeError(f"Unsupported tabular input type: {type(raw).__name__}")

        if redact_pii:
            for col in df.select_dtypes(include=["object", "string"]).columns:
                df[col] = df[col].astype(str).map(redact_pii_text)

        target_data: np.ndarray | None = None
        excluded: list[str] = []
        if target_column is not None:
            if target_column not in df.columns:
                raise KeyError(f"Requested target_column '{target_column}' not found in tabular columns.")
            target_data = df[target_column].to_numpy()
            if not include_target_in_features:
                df = df.drop(columns=[target_column])
                excluded.append(target_column)
        for ex_col in exclude_columns or []:
            if ex_col in df.columns:
                df = df.drop(columns=[ex_col])
                excluded.append(ex_col)

        missing_count = int(df.isna().sum().sum())
        total_cells = max(1, int(df.shape[0] * max(1, df.shape[1])))
        dup_count = int(df.duplicated().sum()) if len(df) > 0 else 0
        fitted_full = False
        warnings: list[str] = []

        if missing_count > 0 and missing_strategy == "drop_or_impute":
            fitted_full = True
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    med = df[col].median()
                    df[col] = df[col].fillna(0.0 if pd.isna(med) else med)
                else:
                    df[col] = df[col].fillna("MISSING")
            warnings.append("Tabular median imputation ran at ingestion; pass evaluation_mode=True or missing_strategy='preserve' for CV-fold imputation.")
        elif missing_count > 0 and missing_strategy == "forward_only":
            df = df.ffill()
        elif missing_count > 0 and missing_strategy == "zero":
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(0.0)
                else:
                    df[col] = df[col].fillna("MISSING")

        ts_vals: list[str] = []
        tz_str: str | None = None
        ts_mono = True
        for ts_col in ("timestamp", "created_at", "event_time", "time", "date"):
            if ts_col in df.columns:
                parsed = pd.to_datetime(df[ts_col], errors="coerce")
                valid = parsed.dropna()
                if len(valid) >= 2:
                    ts_mono = bool(valid.is_monotonic_increasing)
                    tz_str = str(valid.dt.tz) if getattr(valid.dt, "tz", None) is not None else None
                    ts_vals = [t.isoformat() for t in valid]
                break

        if dup_count > 0:
            warnings.append(f"Detected {dup_count} duplicate rows.")
        if missing_count > 0:
            warnings.append(f"Handled {missing_count} missing cells via '{missing_strategy}'.")

        feature_cols = list(map(str, df.columns))
        quality = DataQualityReport(
            sample_count=len(df),
            feature_count=int(df.shape[1]),
            missing_values=missing_count,
            missing_ratio=round(missing_count / total_cells, 4),
            duplicate_rows=dup_count,
            detected_types={str(c): str(df[c].dtype) for c in df.columns},
            warnings=warnings,
        )
        schema_info = {
            "columns": feature_cols,
            "feature_columns": feature_cols,
            "excluded_columns": excluded,
            "target_column": target_column,
        }
        ts_meta = {
            "timestamps": ts_vals,
            "timezone": tz_str,
            "timestamps_monotonic": ts_mono,
            "fitted_on_full_dataset": fitted_full,
            "feature_columns": feature_cols,
            "excluded_columns": excluded,
            "target_data": target_data,
        }
        return df, quality, schema_info, ts_meta

    @staticmethod
    def _normalize_timeseries(
        raw: Any,
        missing_strategy: str,
        *,
        timestamp_column: str | None = None,
        order_policy: str = "preserve",
        target_column: str | None = None,
        exclude_columns: list[str] | None = None,
        forecast_horizon: int = 0,
    ) -> tuple[np.ndarray, DataQualityReport, dict[str, Any], dict[str, Any]]:
        if forecast_horizon < 0:
            raise ValueError("forecast_horizon must be >= 0.")
        timestamps: list[str] = []
        timezone_str: str | None = None
        ts_monotonic = True
        warnings: list[str] = []
        feature_columns: list[str] = []
        excluded: list[str] = []
        target_data: np.ndarray | None = None

        if isinstance(raw, pd.DataFrame):
            df_in = raw.copy()
            ts_col = timestamp_column
            if ts_col is None:
                for cand_col in ("timestamp", "created_at", "event_time", "time", "date"):
                    if cand_col in df_in.columns:
                        ts_col = cand_col
                        break
            if ts_col and ts_col in df_in.columns:
                parsed = pd.to_datetime(df_in[ts_col], errors="coerce")
                valid = parsed.dropna()
                if len(valid) >= 2:
                    ts_monotonic = bool(valid.is_monotonic_increasing)
                    timezone_str = str(valid.dt.tz) if getattr(valid.dt, "tz", None) is not None else None
                    if not ts_monotonic:
                        if order_policy == "reject":
                            raise ValueError("Non-monotonic time-series timestamps rejected (order_policy='reject').")
                        if order_policy == "sort":
                            df_in = df_in.assign(_upi_ts=parsed).sort_values("_upi_ts", kind="mergesort").drop(columns=["_upi_ts"])
                            parsed = pd.to_datetime(df_in[ts_col], errors="coerce")
                            ts_monotonic = True
                            warnings.append(f"Sorted non-monotonic timestamps on '{ts_col}'.")
                        else:
                            warnings.append(f"Non-monotonic timestamps detected on '{ts_col}'.")
                    timestamps = [t.isoformat() for t in parsed.dropna()]

            drop_cols: list[str] = []
            if ts_col and ts_col in df_in.columns:
                drop_cols.append(ts_col)
                excluded.append(ts_col)
            if target_column is not None:
                if target_column not in df_in.columns:
                    raise KeyError(f"Requested time-series target_column '{target_column}' not found in columns.")
                target_data = df_in[target_column].to_numpy()
                drop_cols.append(target_column)
                excluded.append(target_column)
            for ex_col in exclude_columns or []:
                if ex_col in df_in.columns and ex_col not in drop_cols:
                    drop_cols.append(ex_col)
                    excluded.append(ex_col)

            feat_df = df_in.drop(columns=drop_cols) if drop_cols else df_in
            num_df = feat_df.select_dtypes(include=[np.number])
            feature_columns = [str(c) for c in num_df.columns]
            arr = num_df.to_numpy(dtype=float)
        elif isinstance(raw, pd.Series):
            arr = raw.to_numpy(dtype=float)
            feature_columns = [str(raw.name or "series")]
        else:
            arr = np.asarray(raw, dtype=float)

        if arr.ndim == 0:
            arr = arr.reshape(1)

        if forecast_horizon > 0:
            if len(arr) <= forecast_horizon:
                raise ValueError(
                    f"Series length {len(arr)} is insufficient for forecast_horizon={forecast_horizon}."
                )
            arr = arr[:-forecast_horizon]
            if target_data is not None:
                target_data = target_data[forecast_horizon:]
            if timestamps:
                timestamps = timestamps[:-forecast_horizon]

        missing_mask = np.isnan(arr)
        missing_count = int(missing_mask.sum())
        if missing_count > 0:
            if missing_strategy in ("keep_nan", "preserve"):
                pass
            elif missing_strategy == "zero":
                arr = np.where(missing_mask, 0.0, arr)
            else:
                # Strictly causal forward-fill ONLY (never bfill() which leaks future values backward!)
                s = pd.DataFrame(arr).ffill().fillna(0.0)
                arr = s.to_numpy(dtype=float).reshape(arr.shape)
                warnings.append("Causal forward-fill applied without backward leakage.")

        length = int(arr.shape[0])
        channels = 1 if arr.ndim == 1 else int(arr.shape[1])
        if not feature_columns:
            feature_columns = [f"ch_{i}" for i in range(channels)]
        quality = DataQualityReport(
            sample_count=length,
            feature_count=channels,
            missing_values=missing_count,
            missing_ratio=round(missing_count / max(1, arr.size), 4),
            detected_types={c: "float64" for c in feature_columns},
            warnings=warnings,
        )
        schema_info = {
            "length": length,
            "channels": channels,
            "columns": feature_columns,
            "feature_columns": feature_columns,
            "excluded_columns": excluded,
            "target_column": target_column,
            "forecast_horizon": forecast_horizon,
            "has_timestamps": len(timestamps) > 0,
            "timezone": timezone_str,
            "timestamps_monotonic": ts_monotonic,
            "causal_forward_only": True,
        }
        ts_meta = {
            "timestamps": timestamps,
            "timezone": timezone_str,
            "timestamps_monotonic": ts_monotonic,
            "missing_indicators": missing_mask.astype(np.uint8) if missing_count > 0 else None,
            "causal_preprocessing": True,
            "fitted_on_full_dataset": False,
            "feature_columns": feature_columns,
            "excluded_columns": excluded,
            "target_data": target_data,
        }
        return arr, quality, schema_info, ts_meta

    @staticmethod
    def _normalize_sequences(raw: Any, redact_pii: bool) -> tuple[list[list[str]], DataQualityReport, dict[str, Any]]:
        seqs: list[list[str]] = []
        if isinstance(raw, str):
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                if redact_pii:
                    line = redact_pii_text(line)
                seqs.append(line.split())
        elif isinstance(raw, list):
            if raw and isinstance(raw[0], (list, tuple)):
                for s in raw:
                    seqs.append([redact_pii_text(str(x)) if redact_pii else str(x) for x in s])
            else:
                seqs.append([redact_pii_text(str(x)) if redact_pii else str(x) for x in raw])
        else:
            raise TypeError(f"Unsupported sequential input type: {type(raw).__name__}")

        vocab = sorted({tok for s in seqs for tok in s})
        quality = DataQualityReport(
            sample_count=len(seqs),
            feature_count=len(vocab),
            detected_types={"sequences": "list[list[str]]"},
        )
        return seqs, quality, {"num_sequences": len(seqs), "vocab_size": len(vocab)}

    @staticmethod
    def _normalize_graph(raw: Any) -> tuple[nx.Graph, DataQualityReport, dict[str, Any]]:
        if isinstance(raw, nx.Graph):
            g = raw.copy()
        elif isinstance(raw, dict) and "edges" in raw:
            g = nx.DiGraph() if raw.get("directed", False) else nx.Graph()
            for n in raw.get("nodes", []):
                if isinstance(n, dict):
                    nid = n.get("id", n.get("name"))
                    g.add_node(nid, **n)
                else:
                    g.add_node(n)
            for e in raw["edges"]:
                if isinstance(e, dict):
                    g.add_edge(e["source"], e["target"], **{k: v for k, v in e.items() if k not in ("source", "target")})
                elif isinstance(e, (list, tuple)) and len(e) >= 2:
                    g.add_edge(e[0], e[1])
        elif isinstance(raw, list):
            g = nx.Graph()
            for e in raw:
                if isinstance(e, (list, tuple)) and len(e) >= 2:
                    g.add_edge(e[0], e[1])
        else:
            raise TypeError(f"Unsupported graph input type: {type(raw).__name__}")

        quality = DataQualityReport(
            sample_count=g.number_of_nodes(),
            feature_count=g.number_of_edges(),
            detected_types={"graph": type(g).__name__},
        )
        return g, quality, {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "directed": g.is_directed()}

    @staticmethod
    def _normalize_text(raw: Any, redact_pii: bool) -> tuple[list[str], DataQualityReport, dict[str, Any]]:
        if isinstance(raw, str):
            docs = [p.strip() for p in raw.split("\n") if p.strip()]
        elif isinstance(raw, list):
            docs = [str(x).strip() for x in raw if str(x).strip()]
        else:
            raise TypeError(f"Unsupported text input type: {type(raw).__name__}")
        if redact_pii:
            docs = [redact_pii_text(d) for d in docs]
        quality = DataQualityReport(
            sample_count=len(docs),
            feature_count=1,
            detected_types={"documents": "list[str]"},
        )
        return docs, quality, {"num_documents": len(docs)}

    @staticmethod
    def _normalize_code(raw: Any) -> tuple[dict[str, Any], DataQualityReport, dict[str, Any]]:
        if isinstance(raw, str):
            sources = {"module.py": raw}
        elif isinstance(raw, dict):
            sources = {str(k): str(v) for k, v in raw.items()}
        else:
            raise TypeError(f"Unsupported code input type: {type(raw).__name__}")

        parsed: dict[str, ast.AST] = {}
        warnings: list[str] = []
        for name, code in sources.items():
            if name.endswith(".py") or "." not in name:
                try:
                    parsed[name] = ast.parse(code)
                except SyntaxError as exc:
                    warnings.append(f"SyntaxError in {name}: {exc}")

        quality = DataQualityReport(
            sample_count=len(parsed),
            feature_count=len(sources),
            detected_types={"ast": "python_ast"},
            warnings=warnings,
        )
        return {"sources": sources, "asts": parsed}, quality, {"files": list(sources.keys())}

    @staticmethod
    def _normalize_media_array(raw: Any, mod: Modality) -> tuple[np.ndarray, DataQualityReport, dict[str, Any]]:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim < 2:
            raise TypeError(f"Modality '{mod.value}' requires >= 2D array input (got shape {arr.shape}).")
        quality = DataQualityReport(
            sample_count=int(arr.shape[0]),
            feature_count=int(arr.size // max(1, arr.shape[0])),
            detected_types={mod.value: f"ndarray{arr.shape}"},
        )
        return arr, quality, {"shape": list(arr.shape)}

    @staticmethod
    def _normalize_spatial(raw: Any) -> tuple[np.ndarray, DataQualityReport, dict[str, Any]]:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise TypeError("Spatial modality requires 2D array of shape (N, >=2) coordinates.")
        quality = DataQualityReport(
            sample_count=int(arr.shape[0]),
            feature_count=int(arr.shape[1]),
            detected_types={"spatial": f"coords({arr.shape[1]}D)"},
        )
        return arr, quality, {"dims": int(arr.shape[1]), "points": int(arr.shape[0])}

    def _normalize_multimodal(
        self, raw: Any, missing_strategy: str, redact_pii: bool
    ) -> tuple[dict[str, DatasetBundle], DataQualityReport, dict[str, Any]]:
        if not isinstance(raw, dict):
            raise TypeError("Multimodal input must be a dict mapping modality_name -> raw_data.")
        bundles: dict[str, DatasetBundle] = {}
        total_samples = 0
        for mod_key, sub_raw in raw.items():
            sub_mod = Modality(mod_key)
            b = self.ingest(sub_raw, modality=sub_mod, missing_strategy=missing_strategy, redact_pii=redact_pii)
            bundles[mod_key] = b
            total_samples += b.quality.sample_count
        quality = DataQualityReport(
            sample_count=total_samples,
            feature_count=len(bundles),
            detected_types={k: v.modality.value for k, v in bundles.items()},
        )
        return bundles, quality, {"modalities": list(bundles.keys())}

    @staticmethod
    def _compute_hash(data: Any, mod: Modality) -> str:
        if isinstance(data, pd.DataFrame):
            return canonical_json_hash(data.to_dict(orient="list"))
        if isinstance(data, np.ndarray):
            return canonical_json_hash(data.tolist())
        if isinstance(data, nx.Graph):
            return canonical_json_hash({"nodes": list(data.nodes()), "edges": list(data.edges())})
        if mod == Modality.CODE and isinstance(data, dict):
            return canonical_json_hash(data.get("sources", {}))
        if mod == Modality.MULTIMODAL and isinstance(data, dict):
            return canonical_json_hash({k: v.dataset_hash for k, v in data.items()})
        return canonical_json_hash(data)

    @staticmethod
    def _hmac_tag(key: bytes, payload: str) -> str:
        # Full 256-bit (64 hex chars) keyed HMAC-SHA256 prevents 64-bit collision ambiguity
        return hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()

    @classmethod
    def _compute_row_fingerprints(
        cls,
        data: Any,
        mod: Modality,
        hmac_key: bytes,
        *,
        max_rows: int = 2000,
    ) -> tuple[list[str], str, float]:
        """Compute keyed HMAC-SHA256 fingerprints with uniform stride coverage."""
        fps: list[str] = []
        total_rows = 0
        if isinstance(data, pd.DataFrame) and len(data) > 0:
            total_rows = len(data)
            cols = [str(c) for c in data.columns]
            step = max(1, total_rows // max_rows)
            for row_idx in range(0, total_rows, step):
                row = data.iloc[row_idx].tolist()
                payload = json.dumps(
                    {
                        "cols": cols,
                        "vals": [round(float(v), 6) if isinstance(v, (int, float, np.floating, np.integer)) and not pd.isna(v) else str(v) for v in row],
                    },
                    sort_keys=True,
                )
                fps.append(cls._hmac_tag(hmac_key, payload))
                if len(fps) >= max_rows:
                    break
        elif isinstance(data, np.ndarray) and len(data) > 0:
            if data.ndim == 1 and len(data) >= 8:
                w = min(8, len(data))
                total_rows = max(1, len(data) - w + 1)
                step = max(1, total_rows // min(250, total_rows))
                for i in range(0, len(data) - w + 1, step):
                    vals = [round(float(x), 6) if np.isfinite(x) else "nan" for x in data[i : i + w]]
                    fps.append(cls._hmac_tag(hmac_key, json.dumps(vals)))
                    if len(fps) >= max_rows:
                        break
            else:
                mat = np.atleast_2d(data)
                total_rows = len(mat)
                step = max(1, total_rows // max_rows)
                for row_idx in range(0, total_rows, step):
                    vals = [round(float(x), 6) if np.isfinite(x) else "nan" for x in np.ravel(mat[row_idx])]
                    fps.append(cls._hmac_tag(hmac_key, json.dumps(vals)))
                    if len(fps) >= max_rows:
                        break
        elif isinstance(data, list) and mod in (Modality.TEXT, Modality.DOCUMENT, Modality.SEQUENTIAL, Modality.EVENT_STREAM, Modality.LOGS) and data:
            total_rows = len(data)
            step = max(1, total_rows // max_rows)
            for idx in range(0, total_rows, step):
                fps.append(cls._hmac_tag(hmac_key, json.dumps(data[idx], default=str, sort_keys=True)))
                if len(fps) >= max_rows:
                    break
        elif mod == Modality.CODE and isinstance(data, dict) and data.get("sources"):
            sources = data["sources"]
            total_rows = len(sources)
            for fname, code_text in sorted(sources.items())[:max_rows]:
                fps.append(cls._hmac_tag(hmac_key, json.dumps({"file": fname, "src": code_text}, sort_keys=True)))

        if not fps:
            return [], "none", 0.0
        coverage = round(min(1.0, len(fps) / max(1, total_rows)), 4)
        return fps, "hmac_sha256", coverage


def assess_sample_overlap(
    fps_a: list[str],
    fps_b: list[str],
    *,
    method_a: str = "hmac_sha256",
    method_b: str = "hmac_sha256",
    key_id_a: str = "none",
    key_id_b: str = "none",
    key_scope_a: str = "none",
    key_scope_b: str = "none",
    coverage_a: float = 1.0,
    coverage_b: float = 1.0,
) -> tuple[float | None, str, float]:
    """
    Estimate overlap WITHOUT ever confusing missing, rotated, ephemeral, or mismatched HMAC keys with zero overlap.
    Returns (overlap_ratio_or_None, status ['UNKNOWN'|'ESTIMATED_LOW'|'ESTIMATED_HIGH'|'VERIFIED'], min_coverage).
    """
    sa = set(fps_a)
    sb = set(fps_b)
    min_cov = round(min(coverage_a, coverage_b), 4)
    if not sa or not sb or method_a in ("none", "stripped_for_public_pack") or method_b in ("none", "stripped_for_public_pack"):
        return None, "UNKNOWN", 0.0
    if method_a != method_b:
        return None, "UNKNOWN", 0.0
    if key_id_a != key_id_b or key_id_a == "none" or key_id_b == "none":
        return None, "UNKNOWN", 0.0
    if key_scope_a == "ephemeral" or key_scope_b == "ephemeral":
        return None, "UNKNOWN", 0.0
    if key_scope_a != "none" and key_scope_b != "none" and key_scope_a != key_scope_b:
        return None, "UNKNOWN", 0.0

    ratio = round(len(sa & sb) / max(1, min(len(sa), len(sb))), 4)
    if ratio >= 0.05:
        return ratio, "ESTIMATED_HIGH", min_cov
    if min_cov >= 0.99:
        return ratio, "VERIFIED", min_cov
    return ratio, "ESTIMATED_LOW", min_cov


def assess_dataset_overlap(ds_a: DatasetBundle, ds_b: DatasetBundle) -> tuple[float | None, str, float]:
    """Compare sample overlap across two DatasetBundles respecting HMAC key ID and key scope."""
    return assess_sample_overlap(
        ds_a.row_fingerprints,
        ds_b.row_fingerprints,
        method_a=ds_a.fingerprint_method,
        method_b=ds_b.fingerprint_method,
        key_id_a=ds_a.fingerprint_key_id,
        key_id_b=ds_b.fingerprint_key_id,
        key_scope_a=ds_a.fingerprint_key_scope,
        key_scope_b=ds_b.fingerprint_key_scope,
        coverage_a=ds_a.fingerprint_coverage,
        coverage_b=ds_b.fingerprint_coverage,
    )


def compute_sample_overlap_ratio(
    fps_a: list[str],
    fps_b: list[str],
    *,
    key_id_a: str = "none",
    key_id_b: str = "none",
    key_scope_a: str = "none",
    key_scope_b: str = "none",
) -> float | None:
    """Return overlap ratio or None when fingerprints/keys are incompatible or unavailable."""
    ratio, _, _ = assess_sample_overlap(
        fps_a,
        fps_b,
        key_id_a=key_id_a,
        key_id_b=key_id_b,
        key_scope_a=key_scope_a,
        key_scope_b=key_scope_b,
    )
    return ratio


def align_forecast_horizon(
    df: pd.DataFrame,
    *,
    target_col: str,
    timestamp_col: str | None = None,
    group_col: str | None = None,
    forecast_horizon: int = 1,
    horizon_unit: str = "rows",
    horizon_timedelta: Any | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series | None, np.ndarray | None, list[str]]:
    """
    Causal group-wise and timestamp-aware forecast horizon alignment.

    Prevents panel-data cross-group target contamination where global array shifting pairs
    entity A's final feature row with entity B's initial target observation, and checks for
    irregular sampling when row-step horizons are combined with timestamps.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    if horizon_unit not in ("rows", "timedelta"):
        raise ValueError(f"Unsupported horizon_unit '{horizon_unit}'; choose 'rows' or 'timedelta'.")
    if horizon_unit == "rows" and forecast_horizon <= 0:
        raise ValueError("forecast_horizon must be >= 1 for row-step horizon alignment.")

    work = df.copy()
    work["_orig_pos"] = np.arange(len(work))
    warnings_out: list[str] = []

    if timestamp_col and timestamp_col in work.columns:
        parsed_ts = pd.to_datetime(work[timestamp_col], errors="coerce")
        if parsed_ts.isna().any():
            raise ValueError(f"Column '{timestamp_col}' contains invalid or missing timestamps during horizon alignment.")
        work["_parsed_ts"] = parsed_ts
    else:
        work["_parsed_ts"] = pd.NaT

    sort_cols = ([group_col] if group_col and group_col in work.columns else []) + (
        ["_parsed_ts"] if timestamp_col and timestamp_col in work.columns else ["_orig_pos"]
    )
    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    # Check irregular sampling cadence inside series when timestamps are available
    if timestamp_col and timestamp_col in work.columns and horizon_unit == "rows":
        dt_seconds: list[float] = []
        grp_iter = (
            [g for _, g in work.groupby(group_col, sort=False)]
            if group_col and group_col in work.columns
            else [work]
        )
        for g_df in grp_iter:
            diffs = g_df["_parsed_ts"].diff().dropna().dt.total_seconds().to_numpy(dtype=float)
            pos_diffs = diffs[diffs > 0]
            dt_seconds.extend(pos_diffs.tolist())
        if len(dt_seconds) >= 3:
            median_dt = float(np.median(dt_seconds))
            if median_dt > 0 and float(np.std(dt_seconds) / median_dt) > 0.15:
                warnings_out.append(
                    "Irregular sampling intervals detected with row-step forecast_horizon; "
                    "consider elapsed-time `horizon_unit='timedelta'` + `horizon_timedelta=...`."
                )

    kept_frames: list[pd.DataFrame] = []
    grp_frames = (
        [g for _, g in work.groupby(group_col, sort=False)]
        if group_col and group_col in work.columns
        else [work]
    )

    if horizon_unit == "timedelta":
        if timestamp_col is None or timestamp_col not in work.columns:
            raise ValueError("horizon_unit='timedelta' requires a valid timestamp column.")
        if horizon_timedelta is None:
            raise ValueError("horizon_unit='timedelta' requires `horizon_timedelta` (e.g., '5min' or Timedelta).")
        delta_td = pd.Timedelta(horizon_timedelta)
        for g_df in grp_frames:
            ts_vals = g_df["_parsed_ts"].to_numpy()
            tgt_vals = g_df[target_col].to_numpy()
            aligned_y: list[Any] = []
            keep_mask = np.zeros(len(g_df), dtype=bool)
            for idx_i in range(len(g_df)):
                cutoff = ts_vals[idx_i] + np.timedelta64(int(delta_td.value), "ns")
                j = int(np.searchsorted(ts_vals, cutoff, side="left"))
                if j < len(g_df):
                    keep_mask[idx_i] = True
                    aligned_y.append(tgt_vals[j])
            sub = g_df.loc[keep_mask].copy()
            if not sub.empty:
                sub[target_col] = aligned_y
                kept_frames.append(sub)
    else:
        h = int(forecast_horizon)
        for g_df in grp_frames:
            if len(g_df) <= h:
                continue
            sub = g_df.iloc[:-h].copy()
            sub[target_col] = g_df[target_col].iloc[h:].to_numpy()
            kept_frames.append(sub)

    if not kept_frames:
        raise ValueError("No aligned rows remain after applying group-wise forecast horizon shift.")

    out = pd.concat(kept_frames, ignore_index=True)
    if timestamp_col and timestamp_col in out.columns:
        out = out.sort_values(["_parsed_ts", "_orig_pos"], kind="mergesort").reset_index(drop=True)
    y_out = out[target_col].to_numpy()
    ts_out = out[timestamp_col].reset_index(drop=True) if timestamp_col and timestamp_col in out.columns else None
    grp_out = out[group_col].to_numpy() if group_col and group_col in out.columns else None
    out = out.drop(columns=[c for c in ("_orig_pos", "_parsed_ts") if c in out.columns])
    return out, y_out, ts_out, grp_out, warnings_out
