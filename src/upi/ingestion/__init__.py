"""Engine 1: Universal Data Ingestion with schema validation, quality checks, and provenance."""

from upi.ingestion.engine import DataQualityReport, DatasetBundle, UniversalIngestionEngine

__all__ = [
    "DataQualityReport",
    "DatasetBundle",
    "UniversalIngestionEngine",
]
