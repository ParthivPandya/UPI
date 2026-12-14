# Maintainers (`MAINTAINERS.md`)

## Current Maintainers

| Name | Role | GitHub Handle | Contact |
|---|---|---|---|
| **Parthiv Pandya** | Creator & Lead Maintainer | [@ParthivPandya](https://github.com/ParthivPandya) | `parthiv.pandya@yahoo.co.in` |

---

## Maintainer Responsibilities

1. **Scientific & Validation Standards:** No PR may weaken Benjamini-Hochberg FDR gating, leakage audits, causal-claim protections, or independent replication tier separation without explicit RFC review (`docs/rfcs/`).
2. **Code & Security Hygiene:** Maintain `ruff check src tests` (0 errors), `bandit -r src -q` (0 findings), and full passing unit/regression/packaging CI before merging.
3. **Backward Compatibility:** Document any breaking envelope or API change in `CHANGELOG.md` and `docs/MIGRATION_GUIDE.md`.
4. **Security Vulnerability Triage:** Acknowledge private security reports cleanly without exposing secret material or public exploit PoCs before patched release tags are published.
5. **Reproducible Benchmarks:** Every release affecting discovery, validation, or transfer engines must re-run `veripattern benchmark` and `scripts/run_reproducible_benchmarks.py` with archived outputs under `benchmarks/results/`.
