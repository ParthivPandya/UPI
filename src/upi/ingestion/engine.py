"""Universal Data Ingestion Engine supporting tabular, time-series, sequential, graph, text, code, and multimodal data."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from upi.core.models import Modality
from upi.core.serialization import canonical_json_hash

_PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
    (re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
]


def redact_pii_text(text: str) -> str:
    """Redact common PII patterns from text."""
    out = text
    for pattern, repl in _PII_PATTERNS:
        out = pattern.sub(repl, out)
    return out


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
    quality: DataQualityReport = Field(default_factory=DataQualityReport)
    schema_info: dict[str, Any] = Field(default_factory=dict)
    row_fingerprints: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    data: Any = None


class UniversalIngestionEngine:
    """Ingests files, in-memory objects, or streams across modalities without forcing a single math representation."""

    def ingest(
        self,
        source: Any,
        *,
        modality: Modality | str = Modality.TABULAR,
        domain: str = "general",
        dataset_id: str | None = None,
        dataset_version: str = "1.0.0",
        source_id: str = "",
        missing_strategy: str = "drop_or_impute",
        redact_pii: bool = False,
        target_column: str | None = None,
    ) -> DatasetBundle:
        mod = Modality(modality) if isinstance(modality, str) else modality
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

        normalized, quality, schema_info = self._normalize(
            raw, mod, missing_strategy=missing_strategy, redact_pii=redact_pii, target_column=target_column
        )
        ds_hash = self._compute_hash(normalized, mod)
        row_fps = self._compute_row_fingerprints(normalized, mod)
        ds_id = dataset_id or f"ds-{mod.value}-{ds_hash[:10]}"

        return DatasetBundle(
            dataset_id=ds_id,
            dataset_version=dataset_version,
            dataset_hash=ds_hash,
            modality=mod,
            domain=domain,
            source_id=source_id,
            source_uri=source_uri,
            pii_redacted=redact_pii,
            quality=quality,
            schema_info=schema_info,
            row_fingerprints=row_fps,
            provenance={
                "source_id": source_id,
                "source_uri": source_uri,
                "missing_strategy": missing_strategy,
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
        if suffix in (".txt", ".log", ".py", ".md"):
            return path.read_text(encoding="utf-8")
        if suffix == ".npy":
            return np.load(path, allow_pickle=False)
        if mod in (Modality.TEXT, Modality.CODE, Modality.LOGS, Modality.DOCUMENT):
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
    ) -> tuple[Any, DataQualityReport, dict[str, Any]]:
        if mod in (Modality.TABULAR, Modality.NUMERICAL):
            return self._normalize_tabular(raw, missing_strategy, redact_pii, target_column)
        if mod in (Modality.TIME_SERIES, Modality.SENSOR, Modality.AUDIO):
            return self._normalize_timeseries(raw, missing_strategy)
        if mod in (Modality.SEQUENTIAL, Modality.EVENT_STREAM, Modality.LOGS):
            return self._normalize_sequences(raw, redact_pii)
        if mod == Modality.GRAPH:
            return self._normalize_graph(raw)
        if mod in (Modality.TEXT, Modality.DOCUMENT):
            return self._normalize_text(raw, redact_pii)
        if mod == Modality.CODE:
            return self._normalize_code(raw)
        if mod in (Modality.IMAGE, Modality.VIDEO):
            return self._normalize_media_array(raw, mod)
        if mod == Modality.SPATIAL:
            return self._normalize_spatial(raw)
        if mod == Modality.MULTIMODAL:
            return self._normalize_multimodal(raw, missing_strategy, redact_pii)
        return self._normalize_tabular(raw, missing_strategy, redact_pii, target_column)

    @staticmethod
    def _normalize_tabular(
        raw: Any, missing_strategy: str, redact_pii: bool, target_column: str | None
    ) -> tuple[pd.DataFrame, DataQualityReport, dict[str, Any]]:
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

        if missing_count > 0 and missing_strategy == "drop_or_impute":
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    med = df[col].median()
                    df[col] = df[col].fillna(0.0 if pd.isna(med) else med)
                else:
                    df[col] = df[col].fillna("MISSING")

        warnings: list[str] = []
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
        return df, quality, schema_info

    @staticmethod
    def _normalize_timeseries(raw: Any, missing_strategy: str) -> tuple[np.ndarray, DataQualityReport, dict[str, Any]]:
        if isinstance(raw, pd.DataFrame):
            num_df = raw.select_dtypes(include=[np.number])
            arr = num_df.to_numpy(dtype=float)
        elif isinstance(raw, pd.Series):
            arr = raw.to_numpy(dtype=float)
        else:
            arr = np.asarray(raw, dtype=float)

        if arr.ndim == 0:
            arr = arr.reshape(1)
        missing_count = int(np.isnan(arr).sum())
        if missing_count > 0 and missing_strategy == "drop_or_impute":
            s = pd.DataFrame(arr).ffill().bfill().fillna(0.0)
            arr = s.to_numpy(dtype=float).reshape(arr.shape)

        length = int(arr.shape[0])
        channels = 1 if arr.ndim == 1 else int(arr.shape[1])
        quality = DataQualityReport(
            sample_count=length,
            feature_count=channels,
            missing_values=missing_count,
            missing_ratio=round(missing_count / max(1, arr.size), 4),
            detected_types={"series": "float64"},
        )
        return arr, quality, {"length": length, "channels": channels}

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
    def _compute_row_fingerprints(data: Any, mod: Modality, *, max_rows: int = 2000) -> list[str]:
        """Compute compact per-row/window SHA-256 prefixes to detect partial sample overlap across hashes."""
        fps: list[str] = []
        if isinstance(data, pd.DataFrame):
            cols = [str(c) for c in data.columns]
            for row in data.itertuples(index=False, name=None):
                payload = json.dumps({"cols": cols, "vals": [round(float(v), 6) if isinstance(v, (int, float, np.floating, np.integer)) else str(v) for v in row]}, sort_keys=True)
                fps.append(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16])
                if len(fps) >= max_rows:
                    break
        elif isinstance(data, np.ndarray):
            if data.ndim == 1 and len(data) >= 8:
                step = max(1, len(data) // min(200, len(data)))
                w = min(8, len(data))
                for i in range(0, len(data) - w + 1, step):
                    vals = [round(float(x), 6) for x in data[i : i + w]]
                    fps.append(hashlib.sha256(json.dumps(vals).encode("utf-8")).hexdigest()[:16])
                    if len(fps) >= max_rows:
                        break
            else:
                for row in np.atleast_2d(data):
                    vals = [round(float(x), 6) for x in np.ravel(row)]
                    fps.append(hashlib.sha256(json.dumps(vals).encode("utf-8")).hexdigest()[:16])
                    if len(fps) >= max_rows:
                        break
        elif isinstance(data, list) and mod in (Modality.TEXT, Modality.DOCUMENT):
            for item in data[:max_rows]:
                fps.append(hashlib.sha256(json.dumps(item, default=str, sort_keys=True).encode("utf-8")).hexdigest()[:16])
        return fps


def compute_sample_overlap_ratio(fps_a: list[str], fps_b: list[str]) -> float:
    """Estimate sample overlap ratio between two datasets using row-identity fingerprints."""
    sa = set(fps_a)
    sb = set(fps_b)
    if not sa or not sb:
        return 0.0
    return round(len(sa & sb) / max(1, min(len(sa), len(sb))), 4)
