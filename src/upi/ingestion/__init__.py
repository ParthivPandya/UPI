"""Engine 1: Universal Data Ingestion with schema validation, quality checks, and provenance."""

from upi.ingestion.engine import (
    DataQualityReport,
    DatasetBundle,
    UniversalIngestionEngine,
    assess_sample_overlap,
    compute_sample_overlap_ratio,
)

__all__ = [
    "DataQualityReport",
    "DatasetBundle",
    "UniversalIngestionEngine",
    "assess_sample_overlap",
    "compute_sample_overlap_ratio",
]
