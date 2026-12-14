# Rebranding Migration Plan (`UPI` → `VeriPattern`)

**Target Product Brand:** **VeriPattern**  
**Rationale:** Eliminate search/brand collision with India's Unified Payments Interface (UPI) while preserving continuity and backward compatibility for existing `upi-engine` (`v0.1.0`–`v0.5.0`) users.

---

## 1. Identifier & Artifact Mapping

| Surface | Old (`UPI`) | New (`VeriPattern`) |
|---|---|---|
| Product Name | Universal Pattern Intelligence (UPI) | **VeriPattern** *(formerly UPI / Universal Pattern Intelligence)* |
| GitHub Repository | `ParthivPandya/UPI` | `ParthivPandya/VeriPattern` |
| PyPI Package | `upi-engine` | `veripattern` |
| Python Import Namespace | `import upi` | `import veripattern` *(plus legacy deprecation shim `import upi`)* |
| Primary CLI Command | `upi` | `veripattern` *(plus `upi` deprecation-warning CLI alias)* |
| TypeScript / npm Package | `@upi-engine/client` (`UPIClient`) | `@veripattern/sdk` (`VeriPatternClient` + `UPIClient` alias) |
| Pack File Extension | `.upipack.json` | `.vpack.json` *(installer accepts both `.vpack.json` and `.upipack.json`)* |
| Default Registry DB | `upi_registry.db` | `veripattern_registry.db` |
| Environment Variables | `UPI_API_KEY`, `UPI_TEST_*` | `VERIPATTERN_API_KEY`, `VERIPATTERN_TEST_*` *(with fallback to `UPI_*`)* |
| Default Schema URIs | `https://upi.dev/...` | `https://veripattern.org/...` |
| Container Image / Service | `upi-api` | `veripattern-api` |

---

## 2. Backward-Compatibility Strategy

1. **Non-Destructive PyPI Continuity:** Never delete historical releases on `pypi.org/project/upi-engine/`. Keep `upi-engine` `0.1.0`–`0.5.0` intact and document the transition to `veripattern` clearly in `docs/MIGRATION_GUIDE.md` and `docs/MANUAL_REBRANDING_ACTIONS.md` (with optional transitional final notice release on `upi-engine` at owner discretion).
2. **Legacy Python Import Shim (`src/upi/`):**
   - `import upi` emits a standard `DeprecationWarning` directing users to `import veripattern` and forwards every top-level symbol and submodule (`upi.core`, `upi.sdk`, `upi.ingestion`, `upi.discovery`, `upi.validation`, `upi.transfer`, `upi.detectors`, `upi.dna`, `upi.packs`, `upi.adapters`, `upi.storage`, `upi.api`, `upi.cli`, `upi.mcp`, `upi.ui`, `upi.privacy`, `upi.drift`, `upi.evolution`, `upi.contradiction`, `upi.composition`, `upi.explanation`, `upi.matching`, `upi.benchmarks`).
   - Legacy `PatternEngine` alias (`from veripattern import PatternEngine`) remains supported alongside the new user-friendly `veripattern.analyze(...)` high-level entrypoint.
3. **Pack & Envelope Interoperability:**
   - Envelope migration handles `envelope_version="1.0.0"` → `"1.1.0"`.
   - `PatternPackManager` loads `.vpack.json` and `.upipack.json` packs identically and validates pinned publisher keys across both starter pack names and upgraded `.vpack.json` bundles.
4. **GitHub Repository Rename Redirects:**
   - GitHub automatically redirects web traffic and `git clone`/`git fetch` URLs from `ParthivPandya/UPI` to `ParthivPandya/VeriPattern`, while local workflows and docs are updated to point cleanly to `ParthivPandya/VeriPattern`.

---

## 3. Execution Order

1. Complete Phase 0 baseline audit docs first.
2. Create `src/veripattern/` package hierarchy cleanly with updated names, schemas, and adapters.
3. Implement `src/upi/` thin compatibility shim + tests verifying backward-compatible imports & deprecation warnings.
4. Update `pyproject.toml`, `sdk/typescript/`, `packs/`, `scripts/`, `examples/`, `.github/workflows/`, `Dockerfile`, `conda/meta.yaml`, and all documentation (`docs/MIGRATION_GUIDE.md`, `README.md`).
5. Validate clean wheel/sdist build, clean venv install (`import veripattern`, `import upi`, `veripattern --help`, `upi --help`), full pytest + ruff + bandit + TypeScript tests.
6. Execute authorized GitHub repository rename (`gh repo rename VeriPattern`) and document manual PyPI Trusted Publisher setup steps in `docs/MANUAL_REBRANDING_ACTIONS.md`.
