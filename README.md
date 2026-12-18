<div align="center">

# VeriPattern *(formerly UPI)*

**Leakage Auditing, Pipeline Permutation Verification & Machine-Discovered Knowledge Validation for Tabular & Time-Series ML**

[![PyPI version](https://img.shields.io/pypi/v/veripattern.svg)](https://pypi.org/project/veripattern/)
[![Docs](https://img.shields.io/badge/docs-mkdocs_pages-teal.svg)](https://parthivpandya.github.io/VeriPattern/)
[![CI](https://github.com/ParthivPandya/VeriPattern/actions/workflows/ci.yml/badge.svg)](https://github.com/ParthivPandya/VeriPattern/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Security: Bandit](https://img.shields.io/badge/security-bandit_0_issues-brightgreen.svg)](docs/SECURITY.md)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](pyproject.toml)

*Audit datasets, scikit-learn `Pipeline`s, text/image splits, and overlapping-label time series for data leakage in sub-second CPU execution—with 4-state `not_evaluated` honesty, SARIF v2.1.0 CI gates, and optional fold-local knowledge discovery without requiring an LLM, GPU, or cloud backend.*

[Quickstart (`veripattern.audit`)](#-quickstart) · [L1–L8 Leakage Taxonomy](#-l1l8-leakage-taxonomy) · [Pipeline & Permutation Audit](#2-audit-datasets--real-sklearn-pipelines-veripatternaudit) · [Reproducible Benchmarks](#-reproducible-benchmarks-veripattern-v080-seed42) · [CLI & Integrations](#-cli-pytest-sarif--framework-integrations) · [Docs](#-documentation-index)

</div>

---

## ⚡ Why VeriPattern?

Machine-learning pipelines fail silently when target proxies, full-data target encodings, pre-fitted scalers, repeated entity IDs, near-duplicate samples, or lookahead features contaminate cross-validation or holdout splits.

**VeriPattern** (`veripattern v0.8.0`, evolved from **Universal Pattern Intelligence / UPI**) separates its fast, standalone leakage auditor (`veripattern.audit`) from full nested-CV discovery (`veripattern.analyze`, `PatternEngine`):

1. **Fast Sub-Second Leakage Audit & Pipeline Inspection (`veripattern.audit`):**
   - **Catches Linear *and* Non-Linear Single-Feature Proxies:** Combines Pearson/Spearman checks with single-feature ROC-AUC and CV depth-2 tree checks (`failure = (signal > 0.5)` and symmetric U-shaped proxies with near-zero linear correlation fail cleanly).
   - **Full-Data Target Encoding & Pre-Scaled Matrix Detection:** Flags deterministic category-to-target rate leakage (`L5`) even after the category column is dropped, plus globally standardized inputs even if no scaler object was supplied.
   - **Candidate Entity/Timestamp Inference & Adversarial Covariate Drift:** Automatically suggests probable entity IDs / datetime columns when omitted, flags overlapping inferred IDs across splits, checks near-duplicates (`L6`), and scores train-vs-test shift via adversarial CV (`L8`).
   - **Audits Real `sklearn` `Pipeline`s + Empirical Label-Permutation Backstop:** Inspects nested pipelines/transformers, detects pre-fit optimism gaps, and runs parallel label-permutation sanity checks (`n_jobs=-1`).
   - **Honest 4-State Semantics (`pass | warn | fail | not_evaluated`):** Omitting `test_data`, `groups`, or `timestamps` yields `INSUFFICIENT_EVIDENCE`—never a fake green check.
2. **Purged Walk-Forward CV, Placebo Baselines & Holdout Reuse Guards:**
   - `PurgedEmbargoedSplit` for overlapping outcome intervals (`label_end_times`), `PlaceboValidator` (shuffled labels, time-shifted labels, random entries), `evaluate_cross_index_transfer`, and `ExperimentRegistry` repeated holdout tracking (`holdout_reuse_leakage`).
3. **CI, Pytest, Text/Image Splits & Signed Provenance:**
   - `veripattern audit`, `veripattern gate --format sarif`, `veripattern.toml` config + audited suppressions, `pytest` plugin (`veripattern_audit` fixture), `.pre-commit-hooks.yaml`, `audit_text_splits`, `audit_image_splits`, PyTorch Lightning / Hugging Face callbacks, `PatternEngine`, and 14-file Ed25519 `veripattern-evidence/` bundles.

---

## 🎯 L1–L8 Leakage Taxonomy

| Taxonomy ID | Category | Implemented Checks (`veripattern.audit`) |
|---|---|---|
| **L1** | Target & Proxy Column Leakage | `target_leakage` (names, Pearson/Spearman, single-feature AUC, CV depth-2 tree, categorical OOF acc) |
| **L2** | Temporal & Future Leakage | `future_leakage`, `horizon_contamination` (future names, timestamp monotonicity, group-wise horizon alignment) |
| **L3** | Pre-Split Preprocessing Leakage | `global_preprocessing_leakage` (nested `Pipeline`/`ColumnTransformer` state + pre-scaled input heuristics) |
| **L4** | Pre-Split Feature Selection Leakage | `feature_selection_leakage` (fitted `SelectKBest` / selectors outside folds) |
| **L5** | Target Encoding & Aggregate Leakage | `target_encoding_leakage` (full-data group-to-target rate determinism & fitted `TargetEncoder`s) |
| **L6** | Duplicates, Near-Duplicates & SMOTE | `train_test_overlap`, `duplicate_rows`, `oversampling_leakage` (exact hashes, RMS standardized distance, SMOTE spacing) |
| **L7** | Group Overlap & Sliding Windows | `group_overlap`, `rolling_window_leakage` (explicit groups, inferred ID overlap, unpurged shifted rows) |
| **L8** | Holdout Adaptation & Covariate Shift | `adversarial_drift` (train-vs-test CV AUC), `holdout_reuse_leakage` (`ExperimentRegistry`), permutation gap |

---

## 🚀 Quickstart

### 1. Installation

```bash
# Minimal local-first core (`veripattern.audit` + tabular/time-series engine)
pip install veripattern

# Modular optional extras
pip install "veripattern[cli]"       # Typer + Rich CLI (`veripattern audit`, `gate`, `analyze`, ...)
pip install "veripattern[api]"       # FastAPI + Uvicorn REST server & HTTP client
pip install "veripattern[gbdt]"      # XGBoost & LightGBM adapters (macOS: `brew install libomp`)
pip install "veripattern[ml]"        # PyTorch MLP adapter
pip install "veripattern[postgres]"  # PostgreSQL + pgvector backend
pip install "veripattern[duckdb]"    # DuckDB analytics backend
pip install "veripattern[mcp]"       # FastMCP server for AI agents
pip install "veripattern[s3]"        # S3-compatible artifact storage (boto3)
pip install "veripattern[all]"       # All optional runtime extras
```

> **Migrating from `upi-engine` (`UPI`)?** Read [`docs/MIGRATION_GUIDE.md`](docs/MIGRATION_GUIDE.md).

### 2. Audit Datasets & Real `sklearn` Pipelines (`veripattern.audit`)

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import veripattern

# 1) Audit a real clinical dataset split (no planted fake traps)
bc = load_breast_cancer(as_frame=True)
df_train, df_test = train_test_split(bc.frame, test_size=0.25, stratify=bc.target, random_state=42)

clean_audit = veripattern.audit(
    df_train,
    target="target",
    test_data=df_test,
    non_temporal=True,
    independent_entities=True,
)
print(clean_audit.summary)
assert not clean_audit.has_failures  # Strong clinical features (AUC~0.975) emit WARN, zero false FAIL

# 2) Catch a non-linear proxy threshold (`failure = signal > 0.5`) AND full-data target encoding
rng = np.random.default_rng(42)
sig = rng.normal(size=200)
leaked_df = pd.DataFrame({
    "signal": sig,
    "dept": rng.choice(["icu", "cardio", "er", "neuro"], size=200),
    "failure": (sig > 0.5).astype(int),
})
leaked_df["dept_rate_enc"] = leaked_df.groupby("dept")["failure"].transform("mean")
bad_audit = veripattern.audit(leaked_df, target="failure", non_temporal=True, independent_entities=True)
assert bad_audit.has_failures
failed_checks = {c.check_id for c in bad_audit.leakage_report.checks if c.status == "fail"}
assert {"target_leakage", "target_encoding_leakage"}.issubset(failed_checks)

# 3) Audit an actual sklearn Pipeline + empirical label-permutation sanity check
pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
pipe_audit = veripattern.audit(
    pipe,
    bc.data,
    bc.target,
    cv=5,
    run_permutation_test=True,
    n_permutations=8,
    non_temporal=True,
    independent_entities=True,
)
assert pipe_audit.permutation_report is not None
assert pipe_audit.permutation_report.observed_cv_score > 0.98
assert pipe_audit.permutation_report.permuted_cv_mean < 0.60
```

### 3. Chronological Walk-Forward Analysis, Nested CV & Holdout Report (`veripattern.analyze`)

```python
import numpy as np
import pandas as pd
import veripattern

rng = np.random.default_rng(42)
t_idx = pd.date_range("2026-01-01", periods=110, freq="5min")
temp = np.sin(np.linspace(0, 8 * np.pi, 110)) + rng.normal(0, 0.35, 110)
vib = 0.6 * temp + rng.normal(0, 0.6, 110)
# Multi-factor noisy target so no single sensor acts as a deterministic post-event proxy
failure = (0.7 * temp + 0.8 * vib + rng.normal(0, 0.4, 110) > 0.5).astype(int)

df_all = pd.DataFrame({
    "timestamp": t_idx,
    "temperature": 50.0 + temp * 5.0,
    "vibration": vib,
    "failure": failure,
})

report = veripattern.analyze(
    df_all.iloc[:80].copy(),
    target="failure",
    task="classification",
    timestamp="timestamp",
    test_data=df_all.iloc[80:].copy(),
    validation="walk_forward",
    forecast_horizon=1,
    independent_entities=True,
    domain="plant_maintenance",
    discover=False,  # Opt-in nested discovery with discover=True when pattern mining is desired
)
print(report.summary)
assert not report.leakage_report.has_failures
assert report.test_report is not None
```

### 4. Purged Label-Span Validation, Placebos & External Auditor Trust

```python
import numpy as np
import pandas as pd
from veripattern import (
    ReplicationEvidence,
    validate_series,
    sign_replication_manifest,
    verify_replication_manifest,
)
from veripattern.packs import TrustedKeyStore, generate_ed25519_keypair

rng = np.random.default_rng(42)
ts = pd.date_range("2026-01-01", periods=120, freq="1h")
f0, f1 = rng.normal(size=120), rng.normal(size=120)
df_ts = pd.DataFrame({
    "ts": ts,
    "label_end": ts + pd.Timedelta(hours=6),
    "f0": f0,
    "f1": f1,
    "y": (0.8 * f0 + 0.7 * f1 > 0.0).astype(int),
})
verdict = validate_series(
    df_ts, target="y", timestamp="ts", label_end_times="label_end",
    forecast_horizon=1, n_splits=4, n_trials=2, n_placebo=10,
)
assert verdict.verdict == "PASS"

priv_aud, pub_aud = generate_ed25519_keypair()
store = TrustedKeyStore()
store.register_auditor("auditor.external", pub_aud, credential_ref="ext-audit-1")
signed = sign_replication_manifest(
    ReplicationEvidence(
        dataset_id="val-cohort-b", dataset_hash="sha256:val",
        source_id="site-b", cohort_id="cohort-b",
        independence_method="external_audit", is_independent_replication=True,
    ),
    private_pem=priv_aud, issuer_id="site-b", auditor_id="auditor.external",
    audit_report_hash="sha256:rep", methodology="purged_walk_forward", split_protocol="site_b",
)
ok, tier, _ = verify_replication_manifest(signed, trusted_keys=store)
assert ok and tier.value == "INDEPENDENTLY_AUDITED"
```

---

## 📊 Reproducible Benchmarks (`veripattern v0.8.0`, `seed=42`)

Reproduce every metric locally into [`benchmarks/results/latest_seed42.json`](benchmarks/results/latest_seed42.json):

```bash
veripattern benchmark
python scripts/run_reproducible_benchmarks.py --seed 42 --output benchmarks/results/latest_seed42.json
# Add --openml when online to include live OpenML-CC18 clean validation probes
```

| Suite / Benchmark | Observed Results (`veripattern v0.8.0`, `seed=42`) — Including Limitations & Misses |
|---|---|
| **Real Clean Datasets (`audit`)** | **`0` false failures** across `breast_cancer` (`569x30`, `warn: target_leakage` on strong feature AUC `0.9755`), `wine` (`178x13`, clean), `diabetes` (`442x10`, clean), `digits` (`1797x64`, clean), plus optional online OpenML IDs `31` (`credit-g`, `1000` rows) & `37` (`pima`, `768` rows) |
| **External L1–L8 Leakage Suite** | Caught **`12/12`** detectable literature leaks (threshold `signal > 0.5`, quadratic zero-corr proxy, categorical 1-to-1 proxy, pre-scaled matrix without scaler arg, pre-fitted `Pipeline`/`SelectKBest`, full-data Target Encoding kept & category-dropped, noisy near-dups, inferred `patient_id` overlap, `+3 sigma` drift, stateful pipeline permutation gap). **Known Miss Published:** `MISS_pure_bivariate_xor_interaction` (2-feature XOR with 0 marginal signal). Overall recall incl. hard miss: `0.9231` |
| **Runtime Comparison (`breast_cancer 569x30`)** | Plain 5-fold `sklearn` CV: `370.25 ms` · **`veripattern.audit`**: `839.16 ms` (`2.27x`) · `analyze(discover=False)`: `655.53 ms` · `audit(pipe, ..., run_permutation_test=True, n_permutations=10)`: `3,688.59 ms` |
| **Original 14-Case Leakage Calibration** | `TPR = 1.0` (`10/10`), `FPR = 0.0` (`0/4`), `Precision = 1.0`, `Recall = 1.0` (`1,426.18 KB` peak heap) |
| **Competitive Baselines (`UCI Wine`, 5-Fold CV)** | `LogisticRegression`: `0.9833` acc (`157.30 ms`) · `VeriPattern + LogReg`: `0.9833` acc / `0.9834` F1 (`10,917.99 ms`) · `RandomForest`: `0.9775` · `PyTorch MLP`: `0.9721` · `LightGBM`: `0.9606` · `XGBoost`: `0.9549` *(honest zero-gain tabular discovery overhead documented in [COMPETITIVE_BENCHMARK_REPORT.md](docs/COMPETITIVE_BENCHMARK_REPORT.md))* |
| **Synthetic Walk-Forward Transfer (`Plant A→C`)** | Motif transfer lifted accuracy **`0.6957 → 0.9739`** (`+0.2783`, `p=0.025021`, `Brier 0.1917 → 0.0301`) vs noise ablation **`0.6696`** *(synthetic phase-shifted signal, wide CI `[+0.0572, +0.4993]`)* |
| **Streaming Scale & Null FDR** | `100,000` streaming rows: `2,116.11 KB` peak heap (`14,646 ms`); `552` Pearson+Spearman null tests: `Precision=1.0`, `Recall=1.0`, `FDR=0.0` |

---

## 💻 CLI, `pytest`, SARIF & Framework Integrations

```bash
# Fast standalone leakage audit (JSON, HTML, SARIF v2.1.0, Markdown Model Info Sheet)
veripattern audit data.csv --target y --test-data holdout.csv --permutation-test --sarif audit.sarif --info-sheet model_card.md --strict

# CI/CD Policy Gate (supports veripattern.toml thresholds/suppressions + SARIF output for GitHub Code Scanning)
veripattern gate data.csv --target y --test-data holdout.csv --format sarif --output veripattern.sarif

# Full nested validation + evidence bundle export & offline purged validation suite
veripattern analyze data.csv --target y --audit-only --html report.html
veripattern analyze data.csv --target y --timestamp ts --test-data holdout.csv --validation walk_forward --horizon 1 --evidence-dir ./veripattern-evidence
veripattern validate-suite data.csv --target y --timestamp ts --label-end-col label_end --horizon 1
veripattern evidence verify ./veripattern-evidence
```

- **`veripattern.toml`:** Configure `[thresholds]` and audited `[suppressions]` (every suppressed check retains its rationale in `suppressed_checks`).
- **Pytest Plugin (`pytest11`):** Use the `veripattern_audit` fixture cleanly in unit tests or pass `--veripattern-fail-on-warn`.
- **Pre-Commit Hook:** Reference `veripattern-gate` via [`.pre-commit-hooks.yaml`](.pre-commit-hooks.yaml).
- **Text, Image & Deep Learning Hooks:** `audit_text_splits(...)`, `audit_image_splits(...)`, `PyTorchLightningLeakageCallback`, `HFTrainerLeakageCallback`, `log_audit_to_mlflow(...)`, `log_audit_to_wandb(...)`, and native Jupyter `_repr_html_()` rendering + Polars `.to_pandas()` conversion.

---

## 📁 Repository Structure

```text
VeriPattern/
├── .github/workflows/          # CI (Python 3.11-3.14, Ubuntu/Win/macOS, TS SDK, Postgres/S3), Benchmarks, CodeQL & OIDC PyPI
├── .pre-commit-hooks.yaml      # Ready-to-use `veripattern-gate` pre-commit hook
├── benchmarks/                 # manifest.json & archived reproducible JSON results
├── conda/meta.yaml             # Conda recipe synchronized with live PyPI SHA-256
├── docs/                       # Trust Center, Benchmarks, Audits, Case Studies, Paper & Migration Guide
├── sdk/typescript/             # @veripattern/sdk
└── src/
    ├── veripattern/
    │   ├── audit/              # Lean standalone audit engine (datasets, Pipelines, SARIF, text/image splits)
    │   ├── leakage/            # 12-check LeakageAuditor + L1-L8 taxonomy mapping
    │   ├── adapters/           # sklearn, categoricals, XGBoost, LightGBM, PyTorch, PL/HF callbacks, MLflow/W&B
    │   ├── firewall/           # ValidationFirewall, CI Gate & Model Info Sheet exporter
    │   ├── validation/         # Purged walk-forward placebos, cross-index transfer, BH/Holm/WRC, Ed25519 trust
    │   ├── registry/           # SQLite ExperimentRegistry with holdout_reuse_leakage tracking & replay
    │   └── analyze.py, sdk/, discovery/, dna/, packs/, storage/, api/, cli/, mcp/
    └── upi/                    # Backward-compatible deprecation shim
```

---

## 📚 Documentation Index

- **Getting Started & Trust:** [Trust & Evidence Center](docs/TRUST_AND_EVIDENCE.md) · [Replication Programme](docs/REPLICATION_PROGRAMME.md) · [API Reference](docs/API_REFERENCE.md) · [Documentation Portal](https://parthivpandya.github.io/VeriPattern/) · [Migration Guide](docs/MIGRATION_GUIDE.md)
- **Benchmarks & Audits:** [Benchmarks](docs/BENCHMARKS.md) · [Competitive Report](docs/COMPETITIVE_BENCHMARK_REPORT.md) · [Feature Matrix](docs/FEATURE_SUPPORT_MATRIX.md) · [Architecture Gap Analysis](docs/ARCHITECTURE_GAP_ANALYSIS.md) · [Changelog](CHANGELOG.md)
- **Security & Governance:** [Security Policy](docs/SECURITY.md) · [Governance](docs/GOVERNANCE.md) · [Maintainers](docs/MAINTAINERS.md) · [License Policy](docs/LICENSE_POLICY.md)

## 📄 License

Distributed under the **Apache License 2.0** — see [LICENSE](LICENSE).
