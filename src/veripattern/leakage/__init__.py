"""VeriPattern leakage diagnostics, L1-L8 taxonomy, and 4-state audit reporting."""

from veripattern.leakage.auditor import (
    LeakageAuditor,
    LeakageAuditReport,
    LeakageCheckResult,
    audit_leakage,
)
from veripattern.leakage.taxonomy import (
    CHECK_TO_TAXONOMY_ID,
    LEAKAGE_TAXONOMY,
    LeakageTaxonomyCategory,
    get_taxonomy_for_check,
)

__all__ = [
    "CHECK_TO_TAXONOMY_ID",
    "LEAKAGE_TAXONOMY",
    "LeakageAuditReport",
    "LeakageAuditor",
    "LeakageCheckResult",
    "LeakageTaxonomyCategory",
    "audit_leakage",
    "get_taxonomy_for_check",
]
