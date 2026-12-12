"""Schema migration registry for backward-compatible Universal Pattern Envelope evolution."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

CURRENT_ENVELOPE_VERSION = "1.1.0"

_MIGRATIONS: dict[str, tuple[str, Callable[[dict[str, Any]], dict[str, Any]]]] = {}


def _migrate_1_0_0_to_1_1_0(payload: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(payload)
    out["envelope_version"] = "1.1.0"
    meta = out.setdefault("metadata", {})
    meta.setdefault("migrated_from", "1.0.0")
    out.setdefault("tags", [])
    return out


_MIGRATIONS["1.0.0"] = ("1.1.0", _migrate_1_0_0_to_1_1_0)


def migrate_envelope(payload: dict[str, Any], target_version: str = CURRENT_ENVELOPE_VERSION) -> dict[str, Any]:
    """Migrate a serialized PatternDefinition dictionary forward to `target_version`."""
    current = deepcopy(payload)
    ver = str(current.get("envelope_version", "1.0.0"))
    visited: set[str] = set()
    while ver != target_version:
        if ver in visited:
            raise ValueError(f"Circular schema migration detected at version {ver}")
        visited.add(ver)
        if ver not in _MIGRATIONS:
            raise ValueError(f"No migration path from envelope_version '{ver}' to '{target_version}'.")
        next_ver, fn = _MIGRATIONS[ver]
        current = fn(current)
        ver = next_ver
    return current
