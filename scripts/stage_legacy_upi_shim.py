"""Build a clean transitional `upi-engine` sdist/wheel pointing users and dependencies to `veripattern`."""

from __future__ import annotations

import argparse
import pathlib
import urllib.request


def verify_veripattern_live_on_pypi(url: str = "https://pypi.org/pypi/veripattern/json") -> None:
    """Abort safely if `veripattern` is not yet live on PyPI (prevents broken dependency resolution)."""
    with urllib.request.urlopen(url, timeout=15) as resp:  # nosec B310
        if resp.status != 200:
            raise SystemExit(
                f"Expected HTTP 200 from {url}, got {resp.status}. Publish `veripattern` first."
            )


def stage_legacy_package(stage_dir: pathlib.Path, *, version: str, license_path: pathlib.Path) -> pathlib.Path:
    """Create minimal pyproject.toml + deprecation README redirecting `upi-engine` -> `veripattern`."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "LICENSE").write_text(license_path.read_text(encoding="utf-8"), encoding="utf-8")
    (stage_dir / "README.md").write_text(
        "# `upi-engine` has been renamed to **`veripattern`**\n\n"
        "> **Deprecation Notice:** Universal Pattern Intelligence (`upi-engine`) has been renamed to "
        "**[VeriPattern](https://pypi.org/project/veripattern/)** (`pip install veripattern`).\n\n"
        f"Installing `upi-engine=={version}` automatically installs `veripattern>={version}` "
        "(which also keeps the deprecated `import upi` and `upi` CLI compatibility shims through `v0.x`).\n\n"
        "```bash\n"
        "pip install veripattern\n"
        "```\n\n"
        "- **PyPI (`veripattern`):** https://pypi.org/project/veripattern/\n"
        "- **GitHub Repository:** https://github.com/ParthivPandya/VeriPattern\n"
        "- **Migration Guide:** https://github.com/ParthivPandya/VeriPattern/blob/main/docs/MIGRATION_GUIDE.md\n",
        encoding="utf-8",
    )
    (stage_dir / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools>=77.0", "wheel"]\nbuild-backend = "setuptools.build_meta"\n\n'
        "[project]\n"
        'name = "upi-engine"\n'
        f'version = "{version}"\n'
        'description = "DEPRECATED: upi-engine has been renamed to veripattern (pip install veripattern)."\n'
        'readme = "README.md"\n'
        'license = "Apache-2.0"\n'
        'license-files = ["LICENSE"]\n'
        'requires-python = ">=3.11"\n'
        'authors = [{name = "Parthiv Pandya", email = "parthiv.pandya@yahoo.co.in"}]\n'
        f'dependencies = ["veripattern>={version}"]\n\n'
        "[project.urls]\n"
        'Homepage = "https://github.com/ParthivPandya/VeriPattern"\n'
        'Repository = "https://github.com/ParthivPandya/VeriPattern"\n'
        '"Moved To" = "https://pypi.org/project/veripattern/"\n',
        encoding="utf-8",
    )
    return stage_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage transitional deprecation package for `upi-engine`.")
    parser.add_argument("--version", default="0.6.0")
    parser.add_argument("--stage-dir", type=pathlib.Path, default=pathlib.Path("/tmp/legacy_upi_pkg"))  # nosec B108
    parser.add_argument("--skip-pypi-check", action="store_true")
    args = parser.parse_args()

    if not args.skip_pypi_check:
        verify_veripattern_live_on_pypi()
    stage_legacy_package(args.stage_dir, version=args.version, license_path=pathlib.Path("LICENSE"))
    print(f"Staged transitional upi-engine=={args.version} in {args.stage_dir}")


if __name__ == "__main__":
    main()
