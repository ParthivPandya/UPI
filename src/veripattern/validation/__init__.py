"""Pattern Evidence, Statistical Validation, Placebo Baselines, Overfitting Corrections & Community Replication."""

from veripattern.validation.engine import (
    ValidationEngine,
    benjamini_hochberg,
    benjamini_hochberg_adjust,
    bonferroni_adjust,
    canonical_replication_manifest,
    deflated_performance_probability,
    evaluate_replication_policy,
    holm_bonferroni_adjust,
    sign_replication_manifest,
    verify_replication_manifest,
    white_reality_check,
)
from veripattern.validation.placebo import PlaceboBaselineReport, PlaceboValidator
from veripattern.validation.programme import (
    ReplicationProgrammeRegistry,
    ReplicationSubmission,
    ReplicationSubmissionStage,
)

__all__ = [
    "PlaceboBaselineReport",
    "PlaceboValidator",
    "ReplicationProgrammeRegistry",
    "ReplicationSubmission",
    "ReplicationSubmissionStage",
    "ValidationEngine",
    "benjamini_hochberg",
    "benjamini_hochberg_adjust",
    "bonferroni_adjust",
    "canonical_replication_manifest",
    "deflated_performance_probability",
    "evaluate_replication_policy",
    "holm_bonferroni_adjust",
    "sign_replication_manifest",
    "verify_replication_manifest",
    "white_reality_check",
]
