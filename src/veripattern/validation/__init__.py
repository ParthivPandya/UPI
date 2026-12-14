"""Pattern Evidence, Statistical Validation, Leakage Guards, and 12-Dimension Confidence."""

from veripattern.validation.engine import (
    ValidationEngine,
    benjamini_hochberg,
    benjamini_hochberg_adjust,
    bonferroni_adjust,
    canonical_replication_manifest,
    evaluate_replication_policy,
    sign_replication_manifest,
    verify_replication_manifest,
)

__all__ = [
    "ValidationEngine",
    "benjamini_hochberg",
    "benjamini_hochberg_adjust",
    "bonferroni_adjust",
    "canonical_replication_manifest",
    "evaluate_replication_policy",
    "sign_replication_manifest",
    "verify_replication_manifest",
]
