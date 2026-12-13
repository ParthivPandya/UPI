
<div align="center">

# Universal Pattern Intelligence (UPI)

**The Open-Source Infrastructure Layer for Reusable Machine-Discovered Knowledge**

[![PyPI version](https://img.shields.io/pypi/v/upi-engine.svg)](https://pypi.org/project/upi-engine/)
[![CI](https://github.com/ParthivPandya/UPI/actions/workflows/ci.yml/badge.svg)](https://github.com/ParthivPandya/UPI/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Security: Bandit](https://img.shields.io/badge/security-bandit_0_issues-brightgreen.svg)](docs/SECURITY.md)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](pyproject.toml)

*Vector DBs store similarity. GraphRAG stores text entities. UPI discovers, validates, versions, exchanges, and transfers verified machine-discovered knowledge—without requiring an LLM, GPU, or vector database.*

[Quickstart](#-quickstart) · [Architecture](#-architecture) · [Comparison](#-how-upi-differs) · [Benchmarks](#-reproducible-benchmarks) · [CLI & API](#-cli-rest-api--mcp-server) · [Docs](#-documentation-index)

</div>

---

## ⚡ Why UPI?

Modern ML pipelines and AI agents repeatedly rediscover the same structures from scratch, discard negative evidence, confuse correlation with causation, and have no reliable way to know whether a pattern learned in one domain will help—or hurt—another.

**UPI is the missing infrastructure layer between raw data, discovered patterns, statistical verification, and reusable intelligence.**

### Non-Negotiable Design Guarantees
- **Zero Mandatory LLM, GPU, or Vector DB:** Runs locally on CPU with standard scientific Python and SQLite (`:memory:` or file-backed WAL).
- **Decoupled Knowledge Entities:** Separates abstract `PatternDefinition` from millions of `PatternOccurrence` rows, `EvidenceBundle`, `ApplicabilityProfile`, `DetectorImplementation`, `EvaluationRecord`, `PatternVersion`, `PatternRelationship`, and `PatternPack`.
- **Anti-False-Discovery Validation:** Occurrence count alone **never** grants `VERIFIED`. Enforces independent replication, bootstrap CIs, permutation/exact tests, Benjamini-Hochberg FDR control, calibration/sensitivity checks, and data/temporal leakage guards.
- **Contradiction Preservation:** Never deletes a dissenting pattern—classifies conflicts as `true_contradiction`, `valid_under_different_conditions`, `different_populations`, `different_time_periods`, `incomplete_evidence`, or `superficial_similarity_only`.
- **Negative-Transfer Detection:** Evaluates cross-domain reuse via controlled k-fold experiments against from-scratch baselines before claiming transfer benefit.

---

## 🧭 How UPI Differs

| Capability | Vector DBs & Embeddings | AI Memory / GraphRAG *(Mem0, Graphiti, Cognee)* | Mining Libs *(SPMF, STUMPY, PM4Py)* | **UPI (`upi-engine`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Works Without an LLM / GPU** | Partial (needs embeddings) | No (LLM extraction) | Yes | **Yes (100% local-first CPU)** |
| **Multi-Modal Discovery** | Embeddings only | Text / entity graphs | Single-modality per library | **Core: Tabular, TS, Seq, Graph, Text, Code AST** *(+ experimental Image/Audio/Video/Spatial descriptors)* |
| **8-Dim Typed Pattern DNA** | Single flat vector | Graph edges + vectors | Raw rules / profiles | **8 independently versioned signatures + explainable mismatch report** |
| **Negative Evidence & FDR Gates** | None | None | Basic support/confidence | **Positive/Negative/Boundary/Contradictory + Moving-Block/Permutation + BH FDR Gating + Causal Guards** |
| **Contradiction Resolution** | Overwrites / ignores | Temporal edge invalidation | None | **6-class conflict diagnosis preserving both patterns** |
| **Negative-Transfer Detection** | None | None | None | **Controlled k-fold baseline vs. pattern-assisted validation (Nadeau-Bengio t-test)** |
| **Signed Exchange & Provenance** | Export dumps | DB-specific | Raw text files | **JSON Schema, JSON-LD, W3C PROV-O, RDF/SHACL, mandatory Ed25519 Packs** |

---

## 📐 Architecture

```mermaid
flowchart LR
    Raw["Raw Data: CSV, TS, Seq, Graphs, Text, AST (+ Exp. Media)"] --> Ing["Engine 1: Universal Ingestion\n(Causal TS, HMAC Privacy, PII Redaction)"]
    Ing --> Disc["Engine 2: Pluggable Discovery\n(+ NoveltyDetector UPI-NOVEL-*)"]
    Disc --> Env["Universal Pattern Envelope\n+ 8-Dimension Pattern DNA"]
    Env --> Val["Evidence & Validation Engine\n(Permutations, BH FDR, Leakage Guards)"]
    Val --> Reg[("Replaceable Registry\nSQLite WAL / Postgres+pgvector / DuckDB / S3")]
    Reg --> Match["Hybrid Matching & Universal Detectors"]
    Reg --> Contra["Contradiction & Composition Grammar"]
    Reg --> Trans["Transferability & Negative-Transfer Check"]
    Reg --> Evo["Immutable Evolution & Drift Monitor"]
    Reg --> Dist["Ed25519 Pattern Packs / Python SDK / FastAPI / CLI / MCP"]
```

---

## 🚀 Quickstart

### 1. Installation

```bash
# Core local-first engine (SQLite + scientific Python + FastAPI + CLI)
pip install upi-engine

# Optional extras
pip install "upi-engine[postgres]"  # PostgreSQL + pgvector backend
pip install "upi-engine[duckdb]"    # DuckDB fast occurrence analytics
pip install "upi-engine[mcp]"       # FastMCP server for AI agents
pip install "upi-engine[ml]"        # PyTorch tensor adapter
pip install "upi-engine[s3]"        # S3-compatible artifact storage adapter (boto3)
pip install "upi-engine[dev]"       # pytest, ruff, bandit, httpx (from source)
```

### 2. 10-Second Python SDK Example

```python
import numpy as np
import pandas as pd
from upi import Modality, PatternEngine, ReplicationEvidence

engine = PatternEngine()  # Local-first SQLite (:memory: or "upi_registry.db")

# 1. Ingest & discover patterns automatically
rng = np.random.default_rng(42)
x = rng.normal(0, 1, 80)
df_train = pd.DataFrame({"load": x, "latency": 2.0 * x + rng.normal(0, 0.2, 80)})

ds_train = engine.ingest(df_train, modality=Modality.TABULAR, domain="systems_telemetry", dataset_id="train-1", source_id="cluster-a")
candidates = engine.discover(ds_train, algorithms=["statistical"])

for cand in candidates:
    engine.register(cand)

# 2. Validate with explicit independent replication (never inferred from hash alone)
x_val = rng.normal(0, 1, 80)
ds_val = engine.ingest(
    pd.DataFrame({"load": x_val, "latency": 2.0 * x_val + rng.normal(0, 0.2, 80)}),
    modality=Modality.TABULAR,
    domain="systems_telemetry",
    dataset_id="val-2",
    source_id="cluster-b",
)

assoc = next(c for c in candidates if c.pattern.pattern_type == "bivariate_association")
rep = ReplicationEvidence(
    dataset_id=ds_val.dataset_id,
    dataset_hash=ds_val.dataset_hash,
    source_id="cluster-b",
    cohort_id="prod-cohort-2",
    independence_method="verified_cohort",
    is_independent_replication=True,
)
report = engine.evaluate(assoc, dataset=ds_val, replication=rep, seed=42)

print("State:", assoc.pattern.lifecycle.verification_state.value)  # verified
print("Overlap:", report.overlap_status, "Replication:", report.replication_status, "FDR p:", report.metrics.get("adjusted_p_value"))
print("W3C PROV-O entities:", list(engine.export_prov_o(assoc.pattern.pattern_id)["entity"].keys()))
```

### 3. Two-Project Cross-Repository Workflow (`Project A → UPI → Project B`)

Run two separate project workflows with isolated SQLite registries exchanging Ed25519-signed packs, pinned publisher key verification, layered detector compatibility checks, mandatory applicability enforcement, and consumer ML / external-repository validation across three clear evidence levels:

```bash
# 1. Genuine external 3-repo AST reuse (cpython asyncio -> cpython email -> src/upi/)
python examples/cross_project_workflow/project_a_publisher/publish_patterns.py --mode external_cross_repo --exchange-dir ./upi_exchange_ext
python examples/cross_project_workflow/project_b_consumer/consume_and_validate.py --mode external_cross_repo --exchange-dir ./upi_exchange_ext

# 2. Partitioned UCI Breast Cancer reuse (Project_A_Subset -> Project_B_Subset + RandomForestClassifier)
python examples/cross_project_workflow/project_a_publisher/publish_patterns.py --mode partitioned_bc --exchange-dir ./upi_exchange
python examples/cross_project_workflow/project_b_consumer/consume_and_validate.py --mode partitioned_bc --exchange-dir ./upi_exchange

# 3. Synthetic vibration motif smoke test (walk-forward CV)
python examples/cross_project_workflow/project_a_publisher/publish_patterns.py --mode synthetic_smoke --exchange-dir ./upi_exchange_syn
python examples/cross_project_workflow/project_b_consumer/consume_and_validate.py --mode synthetic_smoke --exchange-dir ./upi_exchange_syn
```

### 3. Install Curated, Ed25519-Signed Starter Pattern Packs

Pack installation verifies Ed25519/HMAC signatures and full-metadata SHA-256 digests by default (pass `--allow-unsigned-local` only for untrusted local dev):

```bash
upi install packs/industrial.vibration-motifs@1.0.0.upipack.json --public-key packs/upi_community_public.pem
upi install packs/software.security-and-ast@1.0.0.upipack.json --public-key packs/upi_community_public.pem
upi install packs/systems.telemetry-patterns@1.0.0.upipack.json --public-key packs/upi_community_public.pem
```

---

## 💻 CLI, REST API & MCP Server

### CLI (`upi`)

```bash
upi discover data.csv --modality tabular --domain telemetry
upi search telemetry
upi inspect <PATTERN_ID>
upi validate <PATTERN_ID> --dataset val.csv --independent --source-id plant-b
upi applicability <PATTERN_ID> --domain telemetry --modality tabular
upi compare <PATTERN_A> <PATTERN_B>
upi export <PATTERN_ID> --format provo    # json | jsonld | provo
upi publish my.pack --name "My Pack"
upi update my.pack
upi uninstall my.pack
upi ui --output upi_explorer.html         # Static Pattern Explorer HTML
upi benchmark                             # Reproducible multi-domain benchmark suite
```

### REST API & Docker

```bash
# Local server with interactive OpenAPI docs at http://127.0.0.1:8000/docs
upi serve --port 8000

# Or run via Docker Compose
docker compose up --build
```

Key endpoints (fail-closed by default unless bound to loopback via `upi serve`; enforces RBAC & SQL-level tenant filtering): `GET /health`, `GET /schema/envelope`, `POST /discover`, `POST /v1/patterns/{id}/evaluations`, `POST /v1/patterns/{id}/replications`, `POST /v1/patterns/{id}/applicability`, `GET /v1/patterns/{id}/evidence`, `GET /v1/patterns/{id}/scorecard`, `POST /search`, `POST /occurrences/scan`, `POST /contradictions`, `POST /compose`, `GET /patterns/{id}/explain`, `GET /patterns/{id}/jsonld`, `GET /patterns/{id}/provo`, `GET /patterns/{id}/turtle`, `GET /patterns/{id}/shacl`, `GET /packs`, `GET /packs/{pack_id}/{version}`, `POST /packs`.

### MCP Server for AI Agents

Expose **validated** UPI patterns (and never raw hallucinated chunks) to Claude, Cursor, or Antigravity:

```bash
upi mcp --db upi_registry.db
```

Exposes tools: `upi_search_patterns`, `upi_explain_pattern`, `upi_discover_tabular`, and `upi_analyze_contradiction`.

---

## 📊 Reproducible Benchmarks

Run the benchmark suite or standalone environment + ablation runner (provenance in [benchmarks/manifest.json](benchmarks/manifest.json)):

```bash
upi benchmark
python scripts/run_reproducible_benchmarks.py --seed 42
```

| Benchmark Suite | Verified Metrics (`seed=42`, `upi-engine v0.5.0`) |
|---|---|
| `industrial_time_series` *(Synthetic)* | Discovered `4` patterns (`motif_found=true`), independent `eval_effect_size=0.386` (`adj_p=0.049505`); `walk_forward` Plant A→C transfer `0.6957 → 0.9739` (`+0.2783`, `95% CI [+0.0572, +0.4993]`, `p=0.025021`, `positive_transfer`, `PR-AUC 0.8501 → 0.9942`, `Brier 0.1917 → 0.0301`) |
| `walk_forward_ablation` *(Synthetic)* | Baseline `0.6957` vs. Unvalidated Per-Row Noise `0.6696` (`delta=-0.0261`, `inconclusive`) vs. UPI Motif `0.9739` (`+0.2783`, `positive_transfer`) |
| `real_world_multidataset` *(Public UCI + External Repos)* | `external_replication`: `asyncio → email → upi_src` (`INDEPENDENCE_VERIFIED`, `3` occurrences across `15` files); `dataset_replication`: UCI Wine (`LR 0.9833`, `RF 0.9773`), UCI Digits 10-class (`PR-AUC 0.9993 → 0.9997`), UCI Diabetes BH batch-FDR (`23` tested, `0` false positives vs. poly baseline `RMSE 57.8634`); `partitioned_project_reuse`: UCI BC A→B `RandomForestClassifier` (`Brier 0.0417 → 0.0409`, `neutral`) |
| `software_and_event_sequences` | Discovered `15` sequential + `2` Python AST patterns, HMAC-verified `top_sequence_verified="verified"` (`eval_support=0.6667`), runtime `24.27 ms` |
| `structured_tabular_and_graph` | Discovered `5` tabular + `2` graph patterns, association `verified` (`adj_p=0.02985`), SQL-ranked search `2.646 ms` |
| `public_uci_comparison_leakage_free` *(Real Public Data, seeds 42/43/44)* | Fold-isolated CV: Baseline `0.9851 ± 0.0139` vs. PCA `0.9833` vs. Vector Cosine `0.9851` vs. UPI `0.9814 ± 0.0166`; Wine→Breast Cancer flagged `inconclusive` (`delta=-0.007`) |
| `quality_and_lifecycle` | 24-col / `552` Pearson+Spearman hypotheses BH FDR Precision `1.0`, Recall `1.0`, F1 `1.0`, FDR `0.0`; supervised/semi-supervised few-shot `0.9259` vs baseline `0.9259`; Drift Delay `0` samples; Peak Memory `1556.69 KB` |
| `scale_and_occurrences` | Batch-inserted `25,000` decoupled occurrences in `312.13 ms`, `4` concurrent paginated queries in `4.542 ms` |

---

## 📁 Repository Structure

```text
UPI/
├── .github/workflows/          # Multi-Python CI (3.11–3.14), TS SDK, clean wheel install & PyPI release
├── benchmarks/                 # Dataset provenance, licenses & split manifest
├── docs/                       # Full architecture, specs, benchmarks, ADRs & RFC template
├── examples/                   # 6 domain/ML examples + separate cross-project A → B workflow
├── packs/                      # 3 Ed25519-signed starter Pattern Packs + public key
├── scripts/                    # Starter pack builder & standalone reproducible benchmark runner
├── sdk/typescript/             # Full typed TypeScript REST client + Node tests
├── src/upi/
│   ├── core/                   # Universal Pattern Envelope, PatternExecutionContract, JSON Schema, PROV-O, RDF/SHACL
│   ├── dna/                    # 8-dimension Pattern DNA, strict config_hash checks & domain/learned similarity
│   ├── ingestion/              # Engine 1: Target-isolated TS/tabular, evaluation_mode, 256-bit HMAC FingerprintKeyring
│   ├── discovery/              # Engine 2: Statistical, Temporal, Sequential, Structural, Semantic, AST, Audio, Media, Cross-Modal, Novelty
│   ├── detectors/              # Layered PatternDetector ABC (units/sampling/version), UnsupportedDetectorError, 1D/multi-D/windowed plugins
│   ├── validation/             # Centralized evaluate_replication_policy(), DerSimonian-Laird & raw-p Fisher/Stouffer meta-analysis, BH FDR
│   ├── matching/               # Hybrid DNA matching & DetectorRegistry-backed OccurrenceScanner
│   ├── contradiction/          # 6-class contradiction analyzer (preserves both patterns)
│   ├── composition/            # Pattern Grammar (->, &, |, when, *, +) & sequence verification
│   ├── transfer/               # Batch transfer FDR + holdout, arbitrary estimators, metric registry, walk-forward CV
│   ├── evolution/              # Immutable split, merge, specialize, generalize, retire, revive
│   ├── drift/                  # KS input, frequency, outcome, quality drift & regression guards
│   ├── explanation/            # Human & machine explanations separating correlation from causation
│   ├── storage/                # Thread-safe SQLite WAL & DuckDB, PostgreSQL+pgvector, MinIO/S3 (with CI/Docker compose harness)
│   ├── packs/                  # Strict key-to-publisher binding, PEP 440 SemVer, full-pack privacy/anti-code-exec verification
│   ├── privacy/                # Secret/PII & anti-exec pack inspector, Laplace DP & federated DP aggregation
│   ├── adapters/               # Scikit-learn (UPITabularPreprocessor, UPIPatternFeatureTransformer), PyTorch, MLflow, OpenML & HF
│   ├── sdk/, api/, cli/, mcp/, ui/, benchmarks/
└── tests/                      # 66 automated unit, integration, security, live-backend, cross-repo & v0.5.0 acceptance tests
```

---

## 📚 Documentation Index

- **Architecture & Decisions:** [Architecture Overview](docs/ARCHITECTURE.md) · [ADR-001](docs/adr/ADR-001-universal-pattern-envelope.md) · [ADR-002](docs/adr/ADR-002-local-first-no-mandatory-llm.md) · [RFC Template](docs/rfcs/0000-template.md)
- **Specifications:** [Universal Pattern Spec](docs/UNIVERSAL_PATTERN_SPEC.md) · [Pattern DNA Spec](docs/PATTERN_DNA_SPEC.md) · [Discovery Engine](docs/DISCOVERY_ENGINE.md) · [Evidence & Validation](docs/EVIDENCE_AND_VALIDATION.md)
- **Transfer, Evolution & Storage:** [Transferability](docs/TRANSFERABILITY.md) · [Pattern Evolution](docs/PATTERN_EVOLUTION.md) · [Storage Backends](docs/STORAGE_BACKENDS.md) · [Plugin Development](docs/PLUGIN_DEVELOPMENT.md)
- **Research & Audits:** [Feature Support Matrix](docs/FEATURE_SUPPORT_MATRIX.md) · [Changelog](CHANGELOG.md) · [Competitor Analysis](docs/COMPETITOR_ANALYSIS.md) · [Research & Prior Art](docs/RESEARCH_AND_PRIOR_ART_REVIEW.md) · [Research References](docs/RESEARCH_REFERENCES.md) · [Current State Audit](docs/CURRENT_STATE_AUDIT.md) · [Gap Analysis](docs/ARCHITECTURE_GAP_ANALYSIS.md) · [Acceptance Criteria](docs/UPI_ACCEPTANCE_CRITERIA.md)
- **Security, Privacy & Governance:** [Security Policy](docs/SECURITY.md) · [Privacy & Federated DP](docs/PRIVACY.md) · [Governance](docs/GOVERNANCE.md) · [License Policy](docs/LICENSE_POLICY.md) · [API Reference](docs/API_REFERENCE.md) · [Benchmarks](docs/BENCHMARKS.md)

---

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [GOVERNANCE.md](docs/GOVERNANCE.md).

```bash
git clone https://github.com/ParthivPandya/UPI.git
cd UPI
pip install -e ".[dev,mcp]"
ruff check src tests && bandit -r src -q && pytest -v
```

## 📄 License

Distributed under the **Apache License 2.0** — see [LICENSE](LICENSE).
