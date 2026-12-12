# Open-Source Governance & Contribution Policy

## Principles

1. **Scientific Validity Over Popularity:** Community upvotes or occurrence counts never promote a pattern to `VERIFIED`. Independent replication and statistical validation gates are mandatory.
2. **Zero Arbitrary Code Execution:** Contributed Pattern Packs must be pure JSON manifests validated against the Envelope JSON Schema.
3. **License Hygiene:** Core UPI is Apache-2.0. Copyleft dependencies (GPL/AGPL such as SPMF or PM4Py) must never be vendored into core; they may only be integrated as optional user-installed plugins.
4. **Schema Evolution (RFC Process):** Breaking changes to `envelope_version` or `dna_schema_version` require a migration path and backward-compatibility schema tests.
5. **Security Disclosures:** Report vulnerabilities privately to maintainers before public disclosure; run `bandit` and `pytest` on all PRs.
