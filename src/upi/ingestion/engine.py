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

from upi.core.models import Modality
from upi.core.serialization import canonical_json_hash
from upi.privacy.policy import redact_sensitive_text, scan_text_for_sensitive_data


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
    fingerprint_coverage: float = 0.0
    provenance: dict[str, Any] = Field(default_factory=dict)
    data: Any = None


class UniversalIngestionEngine:
    """Ingests files, in-memory objects, or streams across modalities with causal-safe preprocessing."""

    def __init__(self, fingerprint_key: bytes | None = None) -> None:
        # Process/engine-scoped secret HMAC key ensures private equality without exposing raw record hashes
        self._fingerprint_key = fingerprint_key or secrets.token_bytes(32)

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
        timestamp_column: str | None = None,
        order_policy: Literal["preserve", "sort", "reject"] = "preserve",
        redact_pii: bool = False,
        target_column: str | None = None,
        fingerprint_key: bytes | None = None,
    ) -> DatasetBundle:
        mod = Modality(modality) if isinstance(modality, str) else modality
        eff_missing = missing_strategy or (
            "forward_only"
            if mod in (Modality.TIME_SERIES, Modality.SENSOR, Modality.AUDIO)
            else "drop_or_impute"
        )
        source_uri = "memory"
        raw = source

        if isinstance(source, (str, Path)):
            p = Path(source)
            if p.exists() and p.is_file():
                source_uri = str(p.resolve())
                raw = self._load_file(p, mod)
            elif mod in (Modality.TEXT, Modality.CODE, Modality.LOGS, Modality.DOCUMENT):
                raw = str(source)
            else:
                raise FileNotFoundError(f"Ingestion source file not found: {source}")

        normalized, quality, schema_info, ts_meta = self._normalize(
            raw,
            mod,
            missing_strategy=eff_missing,
            redact_pii=redact_pii,
            target_column=target_column,
            timestamp_column=timestamp_column,
            order_policy=order_policy,
        )
        ds_hash = self._compute_hash(normalized, mod)
        hmac_key = fingerprint_key or self._fingerprint_key
        row_fps, fp_method, fp_cov = self._compute_row_fingerprints(normalized, mod, hmac_key)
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
            fingerprint_coverage=fp_cov,
            provenance={
                "source_id": source_id,
                "source_uri": source_uri,
                "missing_strategy": eff_missing,
                "order_policy": order_policy,
                "causal_preprocessing": bool(ts_meta.get("causal_preprocessing", eff_missing != "drop_or_impute" or mod != Modality.TABULAR)),
                "bfill_used": False,
                "fitted_on_full_dataset": bool(ts_meta.get("fitted_on_full_dataset", False)),
                "pii_redacted": redact_pii,
                "target_column": target_column,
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
        timestamp_column: str | None,
        order_policy: str,
    ) -> tuple[Any, DataQualityReport, dict[str, Any], dict[str, Any]]:
        if mod in (Modality.TABULAR, Modality.NUMERICAL):
            return self._normalize_tabular(raw, missing_strategy, redact_pii, target_column)
        if mod in (Modality.TIME_SERIES, Modality.SENSOR, Modality.AUDIO):
            return self._normalize_timeseries(
                raw, missing_strategy, timestamp_column=timestamp_column, order_policy=order_policy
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
        return self._normalize_tabular(raw, missing_strategy, redact_pii, target_column)

    @staticmethod
    def _normalize_tabular(
        raw: Any, missing_strategy: str, redact_pii: bool, target_column: str | None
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
            warnings.append("Tabular median imputation ran at ingestion; pass missing_strategy='preserve' for CV-fold imputation.")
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

        quality = DataQualityReport(
            sample_count=len(df),
            feature_count=int(df.shape[1]),
            missing_values=missing_count,
            missing_ratio=round(missing_count / total_cells, 4),
            duplicate_rows=dup_count,
            detected_types={str(c): str(df[c].dtype) for c in df.columns},
            warnings=warnings,
        )
        schema_info = {"columns": list(map(str, df.columns)), "target_column": target_column}
        ts_meta = {
            "timestamps": ts_vals,
            "timezone": tz_str,
            "timestamps_monotonic": ts_mono,
            "fitted_on_full_dataset": fitted_full,
        }
        return df, quality, schema_info, ts_meta

    @staticmethod
    def _normalize_timeseries(
        raw: Any,
        missing_strategy: str,
        *,
        timestamp_column: str | None = None,
        order_policy: str = "preserve",
    ) -> tuple[np.ndarray, DataQualityReport, dict[str, Any], dict[str, Any]]:
        timestamps: list[str] = []
        timezone_str: str | None = None
        ts_monotonic = True
        warnings: list[str] = []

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
            num_df = df_in.select_dtypes(include=[np.number])
            arr = num_df.to_numpy(dtype=float)
        elif isinstance(raw, pd.Series):
            arr = raw.to_numpy(dtype=float)
        else:
            arr = np.asarray(raw, dtype=float)

        if arr.ndim == 0:
            arr = arr.reshape(1)

        missing_mask = np.isnan(arr)
        missing_count = int(missing_mask.sum())
        if missing_count > 0:
            if missing_strategy == "keep_nan":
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
        quality = DataQualityReport(
            sample_count=length,
            feature_count=channels,
            missing_values=missing_count,
            missing_ratio=round(missing_count / max(1, arr.size), 4),
            detected_types={"series": "float64"},
            warnings=warnings,
        )
        schema_info = {
            "length": length,
            "channels": channels,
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
        return hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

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
        elif isinstance(data, list) and mod in (Modality.TEXT, Modality.DOCUMENT) and data:
            total_rows = len(data)
            step = max(1, total_rows // max_rows)
            for idx in range(0, total_rows, step):
                fps.append(cls._hmac_tag(hmac_key, json.dumps(data[idx], default=str, sort_keys=True)))
                if len(fps) >= max_rows:
                    break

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
    coverage_a: float = 1.0,
    coverage_b: float = 1.0,
) -> tuple[float | None, str, float]:
    """
    Estimate overlap WITHOUT ever confusing missing fingerprints with zero overlap.
    Returns (overlap_ratio_or_None, status ['UNKNOWN'|'ESTIMATED_LOW'|'ESTIMATED_HIGH'|'VERIFIED'], min_coverage).
    """
    sa = set(fps_a)
    sb = set(fps_b)
    min_cov = round(min(coverage_a, coverage_b), 4)
    if not sa or not sb or method_a in ("none", "stripped_for_public_pack") or method_b in ("none", "stripped_for_public_pack"):
        return None, "UNKNOWN", 0.0
    if method_a != method_b:
        return None, "UNKNOWN", 0.0

    ratio = round(len(sa & sb) / max(1, min(len(sa), len(sb))), 4)
    if ratio >= 0.05:
        return ratio, "ESTIMATED_HIGH", min_cov
    if min_cov >= 0.99:
        return ratio, "VERIFIED", min_cov
    return ratio, "ESTIMATED_LOW", min_cov


def compute_sample_overlap_ratio(fps_a: list[str], fps_b: list[str]) -> float | None:
    """Return overlap ratio or None when fingerprints are unavailable (never maps UNKNOWN to 0.0)."""
    ratio, _, _ = assess_sample_overlap(fps_a, fps_b)
    return ratio
