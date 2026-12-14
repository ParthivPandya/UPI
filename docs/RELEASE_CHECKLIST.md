# Release Checklist (`RELEASE_CHECKLIST.md`)

Follow every gate sequentially before tagging a new release (`vX.Y.Z`):

1. **Version Synchronization:**
   - Verify matching version across `pyproject.toml`, `src/veripattern/_version.py`, `sdk/typescript/package.json`, `benchmarks/manifest.json`, `conda/meta.yaml`, `README.md`, and `CHANGELOG.md`.
2. **Quality & Security Gates:**
   - `ruff check src tests` -> **0 errors**
   - `bandit -r src -q` -> **0 findings**
   - `pytest -v` -> **0 failures** (document explicitly any live external-service tests skipped cleanly when containers are absent)
   - `node --experimental-strip-types --test sdk/typescript/veripattern-client.test.mjs sdk/typescript/upi-client.test.mjs` -> **all passing**
3. **Reproducible Benchmark Verification:**
   - Run `python scripts/run_reproducible_benchmarks.py --seed 42 --output benchmarks/results/latest_seed42.json`.
   - Confirm no metric tables contain unverified or stale claims.
4. **Packaging & Clean Environment Install Verification:**
   - Build artifacts cleanly: `python -m build` and `twine check dist/*`.
   - Install wheel inside a fresh venv: verify `import veripattern`, legacy `import upi` (`DeprecationWarning`), `veripattern --help`, and `upi --help`.
   - Verify `docker build` non-root user + `/health` check when Docker daemon is available.
5. **Release & PyPI Verification:**
   - Create annotated tag `vX.Y.Z` on `ParthivPandya/VeriPattern`.
   - Publish GitHub Release; confirm `.github/workflows/release.yml` OIDC Trusted Publishing succeeds on PyPI.
   - Verify `pip install veripattern==X.Y.Z` resolves from PyPI.
