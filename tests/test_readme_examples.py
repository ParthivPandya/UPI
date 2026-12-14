"""Verify README Python code blocks execute against current SDK and pyproject.toml matches __version__."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

from veripattern import __version__

ROOT = Path(__file__).resolve().parent.parent


def test_package_version_consistency():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == __version__
    assert "s3" in pyproject["project"]["optional-dependencies"]


def test_readme_python_examples_execute(tmp_path):
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\s*\n(.*?)```", readme_text, flags=re.DOTALL)
    assert len(blocks) >= 1
    for idx, code in enumerate(blocks):
        script_path = tmp_path / f"readme_block_{idx}.py"
        script_path.write_text(code, encoding="utf-8")
        res = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(tmp_path),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"README Python block #{idx} failed:\n{res.stderr}\n{res.stdout}"
