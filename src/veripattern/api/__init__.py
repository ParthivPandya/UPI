"""Optional FastAPI REST API for VeriPattern (install with ``pip install \"veripattern[api]\"``)."""

from __future__ import annotations

from typing import Any

__all__ = ["create_app"]


def __getattr__(name: str) -> Any:
    if name == "create_app":
        try:
            from veripattern.api.app import create_app
        except ImportError as exc:
            missing = exc.name or "fastapi/uvicorn"
            raise ImportError(
                f"VeriPattern REST API requires optional dependencies (missing '{missing}'). "
                'Install with `pip install "veripattern[api]"`.'
            ) from exc
        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
