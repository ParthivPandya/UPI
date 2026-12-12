# Universal Pattern Intelligence (UPI)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit_0_issues-brightgreen.svg)](docs/SECURITY.md)

**Vector DBs store similarity. GraphRAG stores text entities. UPI stores validated, transferable machine-discovered knowledge.**

UPI is an open-source, **LLM-independent, GPU-independent, local-first** infrastructure layer for discovering, representing, validating, exchanging, composing, and reusing machine-discovered patterns across domains, modalities, and ML systems.

---

## Why UPI?

Most ML and data-mining pipelines rediscover patterns from scratch, discard negative evidence, and have no way to test whether a pattern discovered in one domain helps—or harms—another.

UPI solves this with:
- **Zero Mandatory External AI Services:** Runs locally on CPU with SQLite (`:memory:` or file-backed). No LLM, GPU, or vector database required.
- **Universal Pattern Envelope + 8-Dimension Pattern DNA:** Decouples abstract `PatternDefinition` from millions of `PatternOccurrence` records, with JSON Schema, JSON-LD, and W3C PROV-O export.
- **Anti-False-Discovery Validation Gates:** Enforces bootstrap CIs, permutation tests, Benjamini-Hochberg FDR control, calibration/sensitivity checks, and data/temporal leakage guards. Occurrence frequency alone **never** grants `VERIFIED`.
- **Contradiction & Composition Engines:** Classifies disagreements without deleting dissenting patterns, and composes patterns via a Pattern Grammar (`->`, `&`, `|`, `when`).
- **Negative-Transfer Detection:** Runs controlled k-fold baseline vs. pattern-assisted experiments before claiming cross-domain transfer benefit.
- **Signed JSON-Only Pattern Packs & MCP Bridge:** Share patterns safely with Ed25519/HMAC signatures (zero arbitrary code execution) and expose validated patterns to AI agents via `upi mcp`.

---

## 10-Second Quickstart

```bash
pip install -e .
```

```python
import numpy as np
import pandas as pd
from upi import PatternEngine

engine = PatternEngine()  # Local-first SQLite

rng = np.random.default_rng(42)
x = rng.normal(0, 1, 80)
df = pd.DataFrame({"load": x, "latency": 2.0 * x + rng.normal(0, 0.2, 80)})

dataset = engine.ingest(df, modality="tabular", domain="systems_telemetry")
candidates = engine.discover(dataset, algorithms=["statistical"])

for cand in candidates:
    engine.register(cand)
    print(cand.pattern.pattern_id, cand.pattern.name, cand.pattern.lifecycle.verification_state.value)
```

### Install Curated, Ed25519-Signed Starter Packs

```bash
upi install packs/industrial.vibration-motifs@1.0.0.upipack.json
upi install packs/software.security-and-ast@1.0.0.upipack.json
upi install packs/systems.telemetry-patterns@1.0.0.upipack.json
```

### CLI, REST API & MCP Server

```bash
upi discover data.csv --modality tabular --domain telemetry
upi search telemetry
upi inspect <PATTERN_ID>
upi validate <PATTERN_ID>
upi compare <PATTERN_A> <PATTERN_B>
upi export <PATTERN_ID> --format provo
upi benchmark
upi serve --port 8000     # FastAPI + OpenAPI docs at /docs
upi mcp                   # Model Context Protocol (MCP) server for AI agents
```

---

## Verified Benchmark Baseline (`upi benchmark`)

| Domain / Suite | Key Observed Metrics (`seed=42`) |
|---|---|
| `industrial_time_series` | Discovered 2 patterns (`motif_found=true`), verified on independent data (`effect_size=0.7635`), `319.5 ms` |
| `software_and_event_sequences` | Discovered 15 sequential + 2 Python AST patterns, `43.75 ms` |
| `structured_tabular_and_graph` | Discovered 5 tabular + 2 graph patterns, association verified (`p=0.004975`), search latency `4.98 ms` |
| `scale_and_occurrences` | Batch-inserted 5,000 decoupled occurrences in `162.63 ms`, paginated query `2.057 ms` |

---

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md) & [ADRs](docs/adr/ADR-001-universal-pattern-envelope.md)
- [Universal Pattern Specification](docs/UNIVERSAL_PATTERN_SPEC.md) & [Pattern DNA Spec](docs/PATTERN_DNA_SPEC.md)
- [Discovery Engine](docs/DISCOVERY_ENGINE.md) & [Evidence & Validation](docs/EVIDENCE_AND_VALIDATION.md)
- [Transferability](docs/TRANSFERABILITY.md) & [Pattern Evolution](docs/PATTERN_EVOLUTION.md)
- [Competitor Analysis](docs/COMPETITOR_ANALYSIS.md) & [Research References](docs/RESEARCH_REFERENCES.md)
- [Security](docs/SECURITY.md), [Privacy](docs/PRIVACY.md), [Governance](docs/GOVERNANCE.md), [License Policy](docs/LICENSE_POLICY.md)
- [API Reference](docs/API_REFERENCE.md), [Plugin Development](docs/PLUGIN_DEVELOPMENT.md), [Storage Backends](docs/STORAGE_BACKENDS.md)

## License

Apache License 2.0 — see [LICENSE](LICENSE).
