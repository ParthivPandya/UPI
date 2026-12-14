"""Engine 1: Universal Data Ingestion with schema validation, quality checks, and provenance."""

from veripattern.ingestion.engine import (
    DataQualityReport,
    DatasetBundle,
    FingerprintKeyring,
    UniversalIngestionEngine,
    assess_dataset_overlap,
    assess_sample_overlap,
    compute_sample_overlap_ratio,
)

__all__ = [
    "DataQualityReport",
    "DatasetBundle",
    "FingerprintKeyring",
    "UniversalIngestionEngine",
    "assess_dataset_overlap",
    "assess_sample_overlap",
    "compute_sample_overlap_ratio",
]
