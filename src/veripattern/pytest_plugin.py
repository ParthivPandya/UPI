"""Pytest plugin (`pytest11`) providing leakage audit fixtures and `--veripattern-fail-on-warn` CLI option."""

from __future__ import annotations

from typing import Any

import pytest


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("veripattern", "VeriPattern ML leakage auditing options")
    group.addoption(
        "--veripattern-config",
        action="store",
        default=None,
        help="Path to veripattern.toml threshold/suppression config file.",
    )
    group.addoption(
        "--veripattern-fail-on-warn",
        action="store_true",
        default=False,
        help="Treat leakage warnings as test failures inside veripattern_audit assertions.",
    )


@pytest.fixture
def veripattern_audit(request: pytest.FixtureRequest):
    """Return a configured helper callable `assert_clean(data_or_pipeline, *args, **kwargs)` for ML tests."""
    from veripattern.audit import audit

    cfg_path = request.config.getoption("--veripattern-config", default=None)
    fail_on_warn = bool(request.config.getoption("--veripattern-fail-on-warn", default=False))

    def _run_and_check(*args: Any, assert_clean: bool = True, **kwargs: Any) -> Any:
        if cfg_path and "config" not in kwargs:
            kwargs["config"] = cfg_path
        report = audit(*args, **kwargs)
        if assert_clean:
            if report.has_failures:
                pytest.fail(f"VeriPattern leakage failure: {report.summary}")
            if fail_on_warn:
                warns = [c.check_id for c in report.leakage_report.checks if c.status == "warn"]
                if warns:
                    pytest.fail(f"VeriPattern warning treated as error: {warns}")
        return report

    return _run_and_check
