"""Optional Typer CLI for VeriPattern (install with ``pip install \"veripattern[cli]\"``)."""

from __future__ import annotations

import sys
from typing import Any

__all__ = ["app", "cli_entrypoint", "legacy_upi_entrypoint"]


def _load_cli_main() -> Any:
    try:
        from veripattern.cli import main as cli_main
    except ImportError as exc:
        missing = exc.name or "typer/rich"
        if missing in {"typer", "rich"} or missing.startswith(("typer.", "rich.")):
            raise ImportError(
                f"VeriPattern CLI requires optional dependencies (missing '{missing}'). "
                'Install with `pip install "veripattern[cli]"`.'
            ) from exc
        raise
    return cli_main


def __getattr__(name: str) -> Any:
    if name == "app":
        return _load_cli_main().app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def cli_entrypoint() -> None:
    """Console entrypoint for ``veripattern`` with actionable missing-extra message."""
    try:
        cli_main = _load_cli_main()
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    cli_main.app()


def legacy_upi_entrypoint() -> None:
    """Deprecated console entrypoint redirecting ``upi`` invocations to ``veripattern``."""
    try:
        cli_main = _load_cli_main()
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    cli_main.legacy_upi_app()
