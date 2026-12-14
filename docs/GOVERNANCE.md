# Open-Source Governance & Contribution Policy (`VeriPattern` / formerly `UPI`)

See [MAINTAINERS.md](MAINTAINERS.md) for current maintainers and [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) for release gates.

## Core Principles

1. **Scientific Validity Over Popularity:** Community upvotes or occurrence counts never promote a pattern to `VERIFIED`. Independent replication, cryptographic/audited provenance tiers, leakage guards, and FDR gates are mandatory.
2. **Zero Arbitrary Code Execution:** Contributed Pattern Packs (`.vpack.json` / `.upipack.json`) must be pure JSON manifests validated against the Envelope JSON Schema and scanned by `PatternHubCatalog`.
3. **License Hygiene:** Core VeriPattern is **Apache-2.0**. Copyleft dependencies (GPL/AGPL such as SPMF or PM4Py) must never be vendored into core; they may only be invoked as optional user-installed plugins.
4. **Schema Evolution (RFC Process):** Breaking changes to `envelope_version` or `dna_schema_version` require a migration path (`veripattern.core.migrations`) and backward-compatibility schema tests.
5. **Security Disclosures:** Report vulnerabilities privately to `parthiv.pandya@yahoo.co.in` before public disclosure; verify `ruff check src tests`, `bandit -r src -q`, and `pytest -v` cleanly on all PRs.
