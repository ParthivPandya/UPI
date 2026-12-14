"""Deprecated legacy `upi` namespace compatibility shim (rebranded to `veripattern`)."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings
from types import ModuleType

warnings.warn(
    "The 'upi' Python package has been rebranded to 'veripattern'. "
    "Please install 'veripattern' and update imports to 'import veripattern' "
    "(the legacy 'upi' compatibility shim will be removed in v1.0.0).",
    DeprecationWarning,
    stacklevel=2,
)

_vp = importlib.import_module("veripattern")


class _UpiLegacyLoader(importlib.abc.Loader):
    """Loads `upi.<submod>` by aliasing the canonical `veripattern.<submod>` module object."""

    def __init__(self, target_name: str) -> None:
        self.target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        target = importlib.import_module(self.target_name)
        sys.modules[spec.name] = target
        return target

    def exec_module(self, module: ModuleType) -> None:
        return None


class _UpiLegacyFinder(importlib.abc.MetaPathFinder):
    """Routes any `upi.*` submodule import to `veripattern.*`."""

    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: object = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith("upi."):
            return None
        target_name = "veripattern." + fullname[4:]
        target_spec = importlib.util.find_spec(target_name)
        if target_spec is None:
            return None
        is_pkg = target_spec.submodule_search_locations is not None
        spec = importlib.machinery.ModuleSpec(
            fullname,
            _UpiLegacyLoader(target_name),
            is_package=is_pkg,
        )
        if is_pkg:
            spec.submodule_search_locations = list(target_spec.submodule_search_locations or [])
        return spec


if not any(isinstance(f, _UpiLegacyFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _UpiLegacyFinder())

__version__ = _vp.__version__
__all__ = list(getattr(_vp, "__all__", []))
for _name in __all__:
    if hasattr(_vp, _name):
        globals()[_name] = getattr(_vp, _name)


def __getattr__(name: str) -> object:
    return getattr(_vp, name)
