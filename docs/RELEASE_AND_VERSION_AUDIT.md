# Release and Version Audit (`RELEASE_AND_VERSION_AUDIT.md`)

**Audit Date:** 2026-12-14  
**Repository:** `https://github.com/ParthivPandya/UPI`  
**Legacy PyPI Package:** `upi-engine` (`https://pypi.org/pypi/upi-engine/json`)

---

## 1. Published History Inventory

| Release Tag | GitHub Release Title | GitHub Published At | PyPI Distribution (`upi-engine`) |
|---|---|---|---|
| `v0.1.0` | `v0.1.0 — Universal Pattern Intelligence (UPI)` | 2026-12-12T19:36:39Z | `0.1.0` |
| `v0.2.0` | `v0.2.0 — Universal Pattern Intelligence (UPI)` | 2026-12-13T06:53:32Z | `0.2.0` |
| `v0.3.0` | `v0.3.0 — Universal Pattern Intelligence (UPI)` | 2026-12-13T08:46:13Z | `0.3.0` |
| `v0.4.0` | `upi-engine v0.4.0` | 2026-12-13T09:48:07Z | `0.4.0` |
| `v0.5.0` | `upi-engine v0.5.0` | 2026-12-13T10:41:27Z | `0.5.0` |

---

## 2. Version & Artifact Consistency Findings (Pre-Rebrand Baseline `v0.5.0`)

| Surface | Inspected Source | Observed Value | Status |
|---|---|---|---|
| Python Package Version (`__version__`) | `src/upi/_version.py` | `"0.5.0"` | Consistent with `pyproject.toml` |
| `pyproject.toml` (`[project].version`) | `pyproject.toml` | `"0.5.0"`, `requires-python = ">=3.11"` | Consistent; Python >=3.11 enforced |
| `CHANGELOG.md` | `CHANGELOG.md` | Top section `[0.5.0] - 2026-12-13` | Consistent with PyPI `0.5.0` |
| `README.md` | `README.md` | References `upi-engine v0.5.0` and `0.5.0` tables | Consistent on Python SDK |
| `benchmarks/manifest.json` | `benchmarks/manifest.json` | `"upi_version": "0.5.0"`, `"manifest_version": "3.0.0"` | Consistent |
| **`sdk/typescript/package.json`** | `sdk/typescript/package.json` | **`"version": "0.3.0"`** | **STALE MISMATCH** (`0.3.0` vs. `0.5.0`) |
| `Dockerfile` | `Dockerfile` | Uses `pip install -e .` as root without `HEALTHCHECK` | **PACKAGING GAP** (`editable` install in container, runs as root) |
| Conda packaging | `conda/meta.yaml` | Absent | **MISSING ARTIFACT** |
| Release Workflow | `.github/workflows/release.yml` | Builds and pushes `upi-engine` on GitHub release published via OIDC Trusted Publishing | Tied to `upi-engine` PyPI project |
| Live Container Service CI | `.github/workflows/ci.yml` | Tests Python `3.11`–`3.14`, Node 22 TS SDK, clean venv wheel build, and PostgreSQL+`pgvector` / S3Mock containers (`3.12`) | Operational, needs brand & benchmark workflow updates |

---

## 3. Target Rebrand Versioning Policy

- Bump to **`0.6.0`** (or next minor release `1.0.0` once all validation/rebrand gates are green — target `0.6.0` for the rebrand & Phase 2–17 hardening milestone, keeping SemVer honesty until external PyPI `veripattern` Trusted Publishing is verified).
- Synchronize version cleanly across:
  - `src/veripattern/_version.py`
  - `src/upi/_version.py` (shim re-export)
  - `pyproject.toml`
  - `sdk/typescript/package.json`
  - `benchmarks/manifest.json`
  - `CHANGELOG.md`
  - `conda/meta.yaml`
