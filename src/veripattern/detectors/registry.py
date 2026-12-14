"""DetectorRegistry resolving the compatible PatternDetector for every PatternFamily."""

from __future__ import annotations

from typing import Any

import numpy as np

from veripattern.core.models import PatternDefinition, PatternFamily, PatternOccurrence
from veripattern.detectors.base import PatternDetector, UnsupportedDetectorError
from veripattern.detectors.plugins import (
    GraphPatternDetector,
    MultimodalPatternDetector,
    SemanticPatternDetector,
    SequentialPatternDetector,
    SoftwareASTPatternDetector,
    StatisticalPatternDetector,
    TemporalPatternDetector,
)
from veripattern.ingestion.engine import DatasetBundle


class DetectorRegistry:
    """Resolves typed PatternDetector implementations strictly (no silent cross-family fallbacks)."""

    def __init__(self) -> None:
        self._by_family: dict[PatternFamily, PatternDetector] = {}
        self._by_name: dict[str, PatternDetector] = {}
        for det in (
            TemporalPatternDetector(),
            StatisticalPatternDetector(),
            SequentialPatternDetector(),
            GraphPatternDetector(),
            SemanticPatternDetector(),
            SoftwareASTPatternDetector(),
            MultimodalPatternDetector(),
        ):
            self.register(det)

    def register(self, detector: PatternDetector) -> None:
        self._by_name[detector.detector_name] = detector
        if detector.detector_name.startswith("veripattern."):
            self._by_name["upi." + detector.detector_name.split("veripattern.", 1)[1]] = detector
        for fam in detector.supported_families:
            self._by_family[fam] = detector

    def resolve(self, pattern: PatternDefinition) -> PatternDetector:
        det_ref = pattern.representations.executable_detector_ref
        if det_ref:
            det_by_name = self._by_name.get(det_ref)
            if det_by_name is None:
                raise UnsupportedDetectorError(
                    f"Pattern '{pattern.pattern_id}' references unknown detector '{det_ref}'."
                )
            return det_by_name
        fam_val: Any = pattern.pattern_family
        if isinstance(fam_val, str):
            try:
                fam_val = PatternFamily(fam_val)
            except ValueError as exc:
                raise UnsupportedDetectorError(f"Unsupported pattern_family '{fam_val}'.") from exc
        det = self._by_family.get(fam_val)
        if det is None:
            raise UnsupportedDetectorError(
                f"No registered PatternDetector supports pattern_family '{fam_val}'."
            )
        return det

    def get_by_name(self, name: str) -> PatternDetector | None:
        return self._by_name.get(name)

    def scan(self, pattern: PatternDefinition, dataset: DatasetBundle) -> list[PatternOccurrence]:
        det = self.resolve(pattern)
        schema = {
            **(dataset.schema_info or {}),
            "modality": dataset.modality.value,
            "domain": dataset.domain,
            "sample_count": dataset.quality.sample_count,
        }
        ok, issues = det.is_compatible(pattern, schema)
        if not ok:
            raise ValueError(f"Incompatible detector execution blocked: {'; '.join(issues)}")
        return det.scan(pattern, dataset)

    def verify_conformance(
        self,
        detector: PatternDetector,
        pattern: PatternDefinition,
        X_sample: Any,
    ) -> dict[str, bool]:
        """Run Universal Pattern Execution Contract conformance checks (determinism, shape, explain)."""
        fitted = detector.fit(pattern, X_sample)
        out1 = np.asarray(fitted.transform(pattern, X_sample), dtype=float)
        out2 = np.asarray(fitted.transform(pattern, X_sample), dtype=float)
        return {
            "deterministic_transform": out1.shape == out2.shape and bool(np.allclose(out1, out2, equal_nan=True)),
            "two_dim_output": out1.ndim == 2 and out1.shape[0] > 0 and out1.shape[1] >= 1,
            "finite_outputs": bool(np.isfinite(out1).all()),
            "explain_implemented": len(fitted.explain(pattern, X_sample)) >= 1,
        }
