<div align="center">

# VeriPattern *(formerly UPI)*

**Leakage-Free ML Validation, Independent Replication & Reusable Machine-Discovered Knowledge Infrastructure**

[![PyPI version](https://img.shields.io/pypi/v/veripattern.svg)](https://pypi.org/project/veripattern/)
[![Docs](https://img.shields.io/badge/docs-mkdocs_pages-teal.svg)](https://parthivpandya.github.io/VeriPattern/)
[![CI](https://github.com/ParthivPandya/VeriPattern/actions/workflows/ci.yml/badge.svg)](https://github.com/ParthivPandya/VeriPattern/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Security: Bandit](https://img.shields.io/badge/security-bandit_0_issues-brightgreen.svg)](docs/SECURITY.md)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](pyproject.toml)

*VeriPattern helps developers determine whether their machine-learning results are trustworthy, whether discovered knowledge genuinely replicates, and whether reusing that knowledge is likely to help or harm—without requiring an LLM, GPU, or cloud vector database.*

[Quickstart](#-quickstart) · [How VeriPattern Differs](#-how-veripattern-differs) · [Architecture](#-architecture) · [Reproducible Benchmarks](#-reproducible-benchmarks) · [CLI & API](#-cli-rest-api--mcp-server) · [Docs](#-documentation-index)

</div>

---

## ⚡ Why VeriPattern?

Machine learning workflows repeatedly fail for avoidable scientific reasons: target leakage, future information in time-series fills, overlapping train/test entities, multiple-testing noise promoted as discovery, and transferring patterns to incompatible populations where they silently degrade accuracy.

**VeriPattern** (`veripattern v0.7.0`, evolved from **Universal Pattern Intelligence / UPI**) focuses on ML validation, provenance, and transfer-risk decisions rather than promising automatic accuracy gains:

1. **Immediate Developer Value (`veripattern.analyze`):** Run a 4-state (`pass | warn | fail | not_evaluated`) 10-point leakage audit, true **fold-local nested discovery** inside every outer CV fold, untouched **`test_data` holdout evaluation**, mixed numeric/categorical preprocessing, and portable `veripattern-evidence/` bundle export.
2. **Scientific Integrity Guarantees:**
   - **Zero Mandatory LLM, GPU, or Vector DB:** Runs locally on CPU with scientific Python and SQLite (`:memory:` or WAL disk storage).
   - **Honest Leakage Coverage Semantics:** Reports `INSUFFICIENT_EVIDENCE` (never green `PASSED`) whenever `test_data`, `groups`, `timestamps`, or `forecast_horizon` are omitted, and recursively inspects nested `Pipeline` / `ColumnTransformer` objects.
   - **Fold-Local Nested Validation & Panel Horizon Integrity:** Discovers & selects patterns inside each outer training fold (`fold_local_discovery_enforced=True`), aligns panel horizons per entity group (`align_forecast_horizon`), and enforces chronological `walk_forward` splits when timestamps exist.
   - **External Auditor Trust Root:** Separates caller assertions from trusted external auditors (`TrustedKeyStore.register_auditor`) with key expiry, revocation, and audit-report hash bindings.
   - **Negative-Transfer Checks & Counterexample Probing:** Evaluates `LogisticRegression`, `Ridge`, `RandomForest`, `XGBoost`, `LightGBM`, and `PyTorch` inside folds + surfaces regime counterexamples (`FalsificationEngine`) and CI gates (`veripattern gate`).

---

## 🧭 How VeriPattern Differs

| Capability | Vector DBs & Embeddings | AI Memory / GraphRAG *(Mem0, Graphiti, Cognee)* | Mining Libs *(SPMF, STUMPY, PM4Py)* | **VeriPattern (`veripattern`)** |
|---|---|---|---|---|
| **Works Without LLM / GPU / Cloud** | Partial | No (LLM extraction) | Yes | **Yes (100% local-first CPU)** |
| **10-Check ML Leakage Auditor** | None | None | None | **Target, Future, Overlap, Group, Scaling, Selector, SMOTE, Window, Horizon** |
| **Multi-Modal Discovery & DNA** | Flat vectors | Text entity graphs | Single modality per library | **8-Dim Typed DNA + Tabular, TS, Seq, Graph, Text, Code AST** *(+ Exp. Media)* |
| **Negative Evidence & FDR Gates** | None | None | Basic support/conf | **Positive/Negative/Boundary/Contradictory + BH FDR + 4-Tier Cryptographic Replication** |
| **Negative-Transfer Check** | None | None | None | **Fold-isolated `walk_forward` & GBDT/PyTorch/sklearn comparison + Nadeau–Bengio CIs** |
| **Experiment Lineage & Replay** | None | None | None | **SQLite `ExperimentRegistry` (packages, code hash, seed replay, stale detection)** |

---

## 📐 Architecture

```mermaid
flowchart LR
    Raw["Tabular, Time-Series, Sequences, Graphs, Text, AST"] --> Leak["10-Check LeakageAuditor & Causal Ingestion"]
    Leak --> Disc["Pluggable Discovery + BH FDR & Novelty"]
    Disc --> Env["Universal Pattern Envelope + 8D Pattern DNA"]
    Env --> Val["Validation & 4-Tier Attestation\n(Permutations, Ed25519 Manifests, Causal Guards)"]
    Val --> Reg[("Replaceable Registry\nSQLite WAL / Postgres+pgvector / DuckDB / S3")]
    Reg --> Trans["Fold-Consistent Transferability\n(sklearn, XGBoost, LightGBM, PyTorch)"]
    Reg --> ExpReg["ExperimentRegistry & Stale Replay"]
    Reg --> Hub["Signed .vpack.json Packs, Hub Moderation,\nFastAPI / Typer CLI / MCP / @veripattern/sdk"]
```

---

## 🚀 Quickstart

### 1. Installation

```bash
# Minimal core engine (numpy, scipy, pandas, scikit-learn, networkx, pydantic, cryptography)
pip install veripattern

# Optional extras
pip install "veripattern[cli]"       # Typer + Rich CLI (`veripattern analyze`, `benchmark`, ...)
pip install "veripattern[api]"       # FastAPI + Uvicorn REST server & HTTP registry client
pip install "veripattern[postgres]"  # PostgreSQL + pgvector backend
pip install "veripattern[duckdb]"    # DuckDB fast occurrence analytics
pip install "veripattern[gbdt]"      # XGBoost & LightGBM adapters (macOS: run `brew install libomp`)
pip install "veripattern[ml]"        # PyTorch MLP adapter
pip install "veripattern[mcp]"       # FastMCP server for AI agents
pip install "veripattern[s3]"        # S3-compatible artifact storage (boto3)
pip install "veripattern[all]"       # All optional runtime extras
```

> **Migrating from `upi-engine` (`UPI`)?** Read [`docs/MIGRATION_GUIDE.md`](docs/MIGRATION_GUIDE.md). Legacy `import upi` and the `upi` CLI alias remain bundled with a deprecation warning through `v0.x`.

### 2. Five-Second Nested Validation, Leakage Audit & Untouched Holdout (`veripattern.analyze`)

```python
import numpy as np
import pandas as pd
import veripattern

rng = np.random.default_rng(42)
t_idx = pd.date_range("2026-01-01", periods=100, freq="5min")
signal = np.sin(np.linspace(0, 8 * np.pi, 100)) + rng.normal(0, 0.15, 100)

df_all = pd.DataFrame({
    "timestamp": t_idx,
    "temperature": 50.0 + signal * 5.0,
    "vibration": signal,
    "failure": (signal > 0.5).astype(int),
})
df_train = df_all.iloc[:75].copy()
df_test = df_all.iloc[75:].copy()  # untouched chronological holdout

report = veripattern.analyze(
    df_train,
    target="failure",
    task="classification",
    timestamp="timestamp",
    test_data=df_test,
    validation="walk_forward",
    forecast_horizon=1,
    independent_entities=True,
    domain="plant_maintenance",
)
print(report.summary)
assert not report.leakage_report.has_failures
assert report.fold_local_discovery_enforced
assert report.test_report is not None
```

### 3. Discovery, External Auditor Trust & Provenance Engine (`PatternEngine`)

```python
import numpy as np
import pandas as pd
from veripattern import (
    Modality,
    PatternEngine,
    ReplicationEvidence,
    sign_replication_manifest,
)
from veripattern.packs import TrustedKeyStore, generate_ed25519_keypair

engine = PatternEngine()
rng = np.random.default_rng(42)
x = rng.normal(0, 1, 80)
ds_train = engine.ingest(
    pd.DataFrame({"load": x, "latency": 2.0 * x + rng.normal(0, 0.2, 80)}),
    modality=Modality.TABULAR,
    domain="systems_telemetry",
    dataset_id="train-1",
    source_id="cluster-a",
)
cands = engine.discover(ds_train, algorithms=["statistical"])
for cand in cands:
    engine.register(cand)

x_val = rng.normal(0, 1, 80)
ds_val = engine.ingest(
    pd.DataFrame({"load": x_val, "latency": 2.0 * x_val + rng.normal(0, 0.2, 80)}),
    modality=Modality.TABULAR,
    domain="systems_telemetry",
    dataset_id="val-2",
    source_id="cluster-b",
)

priv_aud, pub_aud = generate_ed25519_keypair()
trust_store = TrustedKeyStore()
# Only keys explicitly registered with role='independent_auditor' can grant INDEPENDENTLY_AUDITED
trust_store.register_auditor("auditor.external", pub_aud, credential_ref="ext-audit-policy-1")

assoc = next(c for c in cands if c.pattern.pattern_type == "bivariate_association")
rep = sign_replication_manifest(
    ReplicationEvidence(
        dataset_id=ds_val.dataset_id,
        dataset_hash=ds_val.dataset_hash,
        source_id="cluster-b",
        cohort_id="prod-cohort-2",
        independence_method="external_audit",
        is_independent_replication=True,
    ),
    private_pem=priv_aud,
    issuer_id="cluster-b",
    auditor_id="auditor.external",
    audit_report_hash="sha256:audit-report-digest",
    methodology="independent_holdout_split",
    split_protocol="disjoint_cluster_b",
)
record = engine.evaluate(assoc, dataset=ds_val, replication=rep, trusted_keys=trust_store, require_cryptographic_attestation=True, seed=42)
print("State:", assoc.pattern.lifecycle.verification_state.value, "| Trust Tier:", record.trust_tier.value)
```

---

## 📊 Reproducible Benchmarks (`veripattern v0.7.0`, `seed=42`)

Reproduce every metric cleanly into [`benchmarks/results/latest_seed42.json`](benchmarks/results/latest_seed42.json):

```bash
veripattern benchmark
python scripts/run_reproducible_benchmarks.py --seed 42 --output benchmarks/results/latest_seed42.json
```

| Suite / Experiment | Observed Results (`veripattern v0.7.0`, `seed=42`) |
|---|---|
| **`industrial_time_series` *(Synthetic Walk-Forward Transfer)*** | Discovered `4` patterns (`motif_found=true`), independent validation (`eff=0.386`, `adj_p=0.049505`); `walk_forward` Plant A→C lifted accuracy **`0.6957 → 0.9739`** (`+0.2783`, `95% CI [+0.0572, +0.4993]`, `p=0.025021`, `positive_transfer`, `PR-AUC 0.8501 → 0.9942`, `Brier 0.1917 → 0.0301`) vs. noise ablation **`0.6696`** (`inconclusive`) |
| **`competitive_baselines` *(`UCI Wine` 5-Fold Stratified CV)*** | `LogisticRegression`: **`0.9833`** (`143.02 ms`, `90.48 KB`) · **`VeriPattern + LogReg`**: **`0.9833`** acc / **`0.9834`** F1 (`16483.08 ms`, `1126.59 KB`) · `RandomForest`: `0.9775` · `PyTorch MLP`: `0.9721` (`143272.32 KB`) · `LightGBM`: `0.9606` · `XGBoost`: `0.9549` *(honest latency/utility trade-off documented in [COMPETITIVE_BENCHMARK_REPORT.md](docs/COMPETITIVE_BENCHMARK_REPORT.md))* |
| **Planted Leakage Traps** | Caught **`5/5`** planted leakage bugs (`target_proxy`, `future_col`, `row_overlap`, `group_overlap`, `prefit_scaler`) with `0` false flags |
| **External Cross-Repo AST (`asyncio → email → src/veripattern/`)** | `INDEPENDENCE_VERIFIED` (`evidence_level="external_replication"`), scanned `15` modules, found `2` AST occurrences |
| **UCI Public Datasets (`Breast Cancer`, `Digits`, `Diabetes`)** | `Breast Cancer RF` (`Brier 0.0417 → 0.0409`, `neutral`), `Digits 5-class RF` (`PR-AUC 0.9993 → 0.9997`, `neutral`), `Diabetes` BH batch-FDR (`23` tested, `0` false promotions vs. poly baseline `RMSE 57.8634`) |
| **Leakage Calibration & 100k Streaming Scale** | `14` labeled scenarios: **`TPR=1.0, FPR=0.0`** (`599.35 ms`, `477.25 KB`); `100,000` streaming rows across `10` chunks: **`20,737 rows/sec`** (`2,115.49 KB` peak heap) |
| **Null-Noise FDR, Drift & SQLite Scale** | `552` Pearson+Spearman tests: `Precision=1.0`, `Recall=1.0`, `F1=1.0`, `FDR=0.0`; `25,000` occurrences batch-inserted in `1283.3 ms`, `4` concurrent queries in `25.691 ms` |

---

## 💻 CLI, REST API & MCP Server

```bash
# High-level audit, nested validation & untouched holdout + portable evidence export
veripattern analyze data.csv --target failure --timestamp ts --test-data holdout.csv --validation walk_forward --horizon 1 --html report.html --evidence-dir ./veripattern-evidence

# Verify portable evidence bundle integrity & run CI policy gate
veripattern evidence verify ./veripattern-evidence
veripattern gate data.csv --target failure --timestamp ts --validation walk_forward --horizon 1

# Discovery, search, validation, packs & servers
veripattern discover data.csv --modality tabular --domain telemetry
veripattern validate <PATTERN_ID> --dataset val.csv --independent --source-id plant-b
veripattern install packs/industrial.vibration-motifs@1.0.0.vpack.json --public-key packs/veripattern_community_public.pem
veripattern benchmark
veripattern serve --port 8000     # OpenAPI at http://127.0.0.1:8000/docs
veripattern mcp                   # FastMCP server for AI agents
```

---

## 📁 Repository Structure

```text
VeriPattern/
├── .github/workflows/          # CI (Python 3.11-3.14, TS SDK, live Postgres/S3), Benchmarks & OIDC PyPI Release
├── benchmarks/                 # manifest.json & archived reproducible JSON results
├── conda/meta.yaml             # Conda-forge recipe draft
├── docs/                       # Audits, Competitive Report, Case Studies, Paper Draft, Migration Guide, ADRs & RFCs
├── examples/                   # 6 domain/ML examples + separate Project A -> Project B cross-repo workflow
├── packs/                      # 3 Ed25519-signed .vpack.json starter packs + veripattern_community_public.pem
├── scripts/                    # Starter pack builder & reproducible benchmark runner
├── sdk/typescript/             # @veripattern/sdk (VeriPatternClient + legacy UPIClient shim)
└── src/
    ├── veripattern/            # Canonical package (analyze, leakage, registry, transfer, validation, adapters, api, cli, mcp, ui)
    └── upi/                    # Tested legacy deprecation-warning compatibility shim
```

---

## 📚 Documentation Index

- **Getting Started, Trust & Migration:** [Trust & Evidence Center](docs/TRUST_AND_EVIDENCE.md) · [Replication Programme](docs/REPLICATION_PROGRAMME.md) · [API Reference](docs/API_REFERENCE.md) · [Documentation Portal](https://parthivpandya.github.io/VeriPattern/) · [Migration Guide (`UPI → VeriPattern`)](docs/MIGRATION_GUIDE.md) · [Case Studies](docs/CASE_STUDIES.md)
- **Benchmarks & Research:** [Competitive Benchmark Report](docs/COMPETITIVE_BENCHMARK_REPORT.md) · [Benchmark Methodology](docs/BENCHMARK_METHODOLOGY.md) · [Research Paper Draft (`PAPER.md`)](docs/PAPER.md) · [Competitor Analysis](docs/COMPETITOR_ANALYSIS.md)
- **Architecture & Audits:** [Current State Audit](docs/CURRENT_STATE_AUDIT.md) · [Feature Support Matrix](docs/FEATURE_SUPPORT_MATRIX.md) · [Brand Decision](docs/BRAND_NAME_DECISION.md) · [Changelog](CHANGELOG.md)
- **Security & Governance:** [Security Policy](docs/SECURITY.md) · [Governance](docs/GOVERNANCE.md) · [Maintainers](docs/MAINTAINERS.md) · [Release Checklist](docs/RELEASE_CHECKLIST.md) · [License Policy](docs/LICENSE_POLICY.md)

## 📄 License

Distributed under the **Apache License 2.0** — see [LICENSE](LICENSE).
