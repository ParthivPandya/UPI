"""Universal Pattern Detector base contract separating knowledge from executable detection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from packaging.version import InvalidVersion, Version

from veripattern.core.models import Modality, PatternDefinition, PatternFamily, PatternOccurrence
from veripattern.ingestion.engine import DatasetBundle


class UnsupportedDetectorError(KeyError):
    """Raised explicitly when no compatible PatternDetector exists for a family or detector ID."""


class PatternDetector(ABC):
    """Contract implemented by family/modality-specific UPI pattern detectors."""

    detector_name: str = "veripattern.detector.base"
    version: str = "1.0.0"
    supported_families: tuple[PatternFamily, ...] = ()
    supported_modalities: tuple[Modality, ...] = ()

    def check_compatibility(
        self,
        pattern: PatternDefinition,
        dataset_schema: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Layered detector compatibility verification:
          1. Modality compatibility
          2. Schema / required attributes alignment
          3. Units & sampling-interval compatibility
          4. Detector version compatibility
          5. Applicability constraints (sample count, exclusions)
        """
        issues: list[str] = []
        mod_ok = True
        schema_ok = True
        units_ok = True
        sampling_ok = True
        version_ok = True
        applicability_ok = True

        mod_val = dataset_schema.get("modality")
        if mod_val and self.supported_modalities and Modality(mod_val) not in self.supported_modalities:
            mod_ok = False
            issues.append(f"Detector '{self.detector_name}' does not support modality '{mod_val}'.")

        cols = dataset_schema.get("columns") or dataset_schema.get("feature_columns")
        if isinstance(cols, list) and pattern.structure.attributes:
            missing = [a for a in pattern.structure.attributes if a not in cols]
            if missing:
                schema_ok = False
                issues.append(f"Missing required attributes: {', '.join(missing)}.")

        op = pattern.context.operating_conditions or {}
        req_units = op.get("units")
        tgt_units = dataset_schema.get("units")
        if req_units is not None and tgt_units is not None and req_units != tgt_units:
            units_ok = False
            issues.append(f"Unit mismatch: pattern requires '{req_units}', target provides '{tgt_units}'.")

        req_dt = op.get("sampling_interval_s")
        tgt_dt = dataset_schema.get("sampling_interval_s")
        if req_dt is not None and tgt_dt is not None and abs(float(req_dt) - float(tgt_dt)) > 1e-6:
            sampling_ok = False
            issues.append(f"Sampling interval mismatch: requires {req_dt}s, target provides {tgt_dt}s.")

        req_ver = op.get("min_detector_version")
        if req_ver:
            try:
                if Version(self.version) < Version(str(req_ver)):
                    version_ok = False
                    issues.append(f"Detector version {self.version} < required {req_ver}.")
            except InvalidVersion:
                version_ok = False
                issues.append(f"Invalid required detector version specification '{req_ver}'.")

        min_n = pattern.context.operating_conditions.get("min_sample_size")
        sc = dataset_schema.get("sample_count")
        if min_n is not None and sc is not None and int(sc) < int(min_n):
            applicability_ok = False
            issues.append(f"Sample count {sc} < minimum required {min_n}.")

        tgt_dom = dataset_schema.get("domain")
        if tgt_dom and str(tgt_dom) in pattern.context.exclusions:
            applicability_ok = False
            issues.append(f"Target domain '{tgt_dom}' is explicitly excluded by pattern context.")

        return {
            "compatible": len(issues) == 0,
            "modality_compatible": mod_ok,
            "schema_compatible": schema_ok,
            "units_compatible": units_ok,
            "sampling_compatible": sampling_ok,
            "version_compatible": version_ok,
            "applicability_compatible": applicability_ok,
            "issues": issues,
        }

    def is_compatible(
        self,
        pattern: PatternDefinition,
        dataset_schema: dict[str, Any],
    ) -> tuple[bool, list[str]]:
        """Verify layered schema/units/sampling/version/modality compatibility."""
        rep = self.check_compatibility(pattern, dataset_schema)
        return bool(rep["compatible"]), list(rep["issues"])

    def fit(self, pattern: PatternDefinition, X: Any, y: Any = None) -> PatternDetector:
        """Fit detector parameters strictly on training data (stateless default no-op)."""
        return self

    @abstractmethod
    def transform(self, pattern: PatternDefinition, X: Any) -> np.ndarray:
        """Produce 2D numeric pattern-signal features (n_samples, k) for downstream ML pipelines."""

    def scan(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        """Scan an ingested DatasetBundle to emit individual PatternOccurrence records."""
        return []

    def explain(self, pattern: PatternDefinition, X: Any) -> list[str]:
        """Return human-readable explanation of signals emitted by this detector."""
        return [f"Detector '{self.detector_name}@{self.version}' applied to pattern '{pattern.pattern_id}'."]

    def evaluate(self, pattern: PatternDefinition, dataset: DatasetBundle) -> dict[str, float]:
        """Compute quick occurrence density / match score statistics on dataset."""
        occs = self.scan(pattern, dataset)
        scores = [o.match_score for o in occs]
        return {
            "occurrence_count": float(len(occs)),
            "mean_match_score": round(float(np.mean(scores)), 4) if scores else 0.0,
        }
