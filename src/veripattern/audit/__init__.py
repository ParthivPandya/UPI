"""Standalone lean leakage audit subpackage for datasets, Pipelines, text/image splits, and SARIF reporting."""

from __future__ import annotations

import inspect as _inspect
import sys as _sys
import types as _types
from typing import Any

from veripattern.audit.modalities import ModalitySplitAuditReport, audit_image_splits, audit_text_splits
from veripattern.audit.runner import AuditSuiteReport, LabelPermutationReport, audit
from veripattern.audit.sarif import export_sarif

__all__ = [
    "AuditSuiteReport",
    "LabelPermutationReport",
    "ModalitySplitAuditReport",
    "audit",
    "audit_image_splits",
    "audit_text_splits",
    "export_sarif",
]


class _CallableAuditModule(_types.ModuleType):
    """Ensure `veripattern.audit(...)` remains directly callable even when submodules are imported."""

    def __call__(self, *args: Any, **kwargs: Any) -> AuditSuiteReport:
        return audit(*args, **kwargs)


_mod = _sys.modules[__name__]
_mod.__class__ = _CallableAuditModule
_mod.__signature__ = _inspect.signature(audit)  # type: ignore[attr-defined]
