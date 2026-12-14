# VeriPattern: Leakage-Free Validation, Independent Replication, and Transferability Infrastructure for Machine-Discovered Knowledge

**Authors:** Parthiv Pandya (`parthiv.pandya@yahoo.co.in`), VeriPattern Contributors  
**Software Repository:** `https://github.com/ParthivPandya/VeriPattern` (`v0.6.0`, Apache-2.0)  

---

## Abstract

Machine learning pipelines frequently rediscover predictive structures from raw data, discard negative or null results, conflate statistical correlation with causal validity, and suffer severe benchmark inflation from subtle data leakage (post-outcome proxies, pre-split preprocessing, non-chronological time-series splits, and overlapping entities). **VeriPattern** (formerly *Universal Pattern Intelligence / UPI*) is an open-source, local-first Python infrastructure library designed to bridge raw pattern discovery, rigorous leakage-free evaluation, cryptographically attested independent replication, and cross-dataset transferability testing without requiring hosted LLMs, GPUs, or vector databases. We present VeriPattern's decoupled knowledge architecture, 10-check pre-flight leakage auditor, fold-isolated preprocessor and detector execution contracts, 4-tier replication attestation hierarchy, and SQLite-backed experiment replay registry, alongside empirical evaluations across public UCI benchmarks, multi-repository Python AST extraction, and chronological sensor simulations.

---

## 1. Statement of Need

While mature tools address individual facets of machine learning workflows—such as `scikit-learn`, `XGBoost`, and `LightGBM` for estimators, `MLflow` for experiment tracking, `STUMPY` and `SPMF` for single-modality mining, and GraphRAG libraries for LLM text extraction—engineers lack a lightweight, model-agnostic layer that enforces:

1. **Structural decoupling** between abstract `PatternDefinition` envelopes, raw `PatternOccurrence` instances, and trained model artifacts.
2. **Automated multiple-testing control** (Benjamini–Hochberg FDR) preventing candidate explosion from promoting false discoveries to verified status.
3. **Strict separation of novelty from validation** and correlation from causal hypotheses.
4. **Leakage-free controlled transferability** (`baseline` vs. `pattern-assisted` models using fold-isolated imputation, scaling, and chronological CV) that explicitly classifies `positive_transfer`, `negative_transfer`, `neutral`, and `inconclusive` outcomes.

---

## 2. System Architecture

### 2.1 High-Level Developer API & Modular Core Engines
Beginners interact through a single entry point `veripattern.analyze(data, target=..., timestamp=..., validation=...)` producing an inspectable JSON/HTML `AnalysisReport`, while advanced users orchestrate `PatternEngine` across decoupled modules:
- **Universal Pattern Envelope & 8-Dimension Pattern DNA:** Pydantic v2 schemas (`PatternDefinition`, `PatternExecutionContract`, W3C PROV-O, JSON-LD, RDF/SHACL) paired with independently hashed structural, semantic, temporal, statistical, relational, context, outcome, and modality signatures (`PatternDNAEngine`) gated by strict `config_hash` compatibility.
- **Universal Ingestion (`UniversalIngestionEngine`):** Preserves chronological timestamps, isolates explicit targets and forecast horizons across normalization paths, avoids future backward-fill imputation (`.bfill()`), and supports key-scoped 256-bit HMAC overlap fingerprinting (`FingerprintKeyring`).
- **10-Check Pre-Flight Leakage Auditor (`LeakageAuditor`):** Screens target/proxy columns, future/lead columns and unsorted timestamps, train/test row overlap, group/entity overlap, duplicate row inflation, pre-fitted global scalers, pre-fitted feature selectors, cross-split cloned oversamples, overlapping sliding windows, and forecast horizon mismatches.
- **Chronological Validation & Inside-Fold Preprocessing Parity (`TransferabilityEngine`):** Fits `SimpleImputer(strategy="median")` identically inside each training fold for both base estimators and pattern detectors, enforces monotonic timestamp ordering, isolates boundary duplicate timestamps across splits, and supports expanding (`walk_forward`), purged (`purged_walk_forward`), and bounded-history (`sliding_walk_forward`) validation using Nadeau–Bengio corrected paired tests.
- **Four-Tier Replication Provenance (`ValidationEngine`):** Explicitly separates `CALLER_ASSERTED`, `ISSUER_IDENTIFIED`, `CRYPTOGRAPHICALLY_ATTESTED`, and `INDEPENDENTLY_AUDITED` dataset attestations backed by Ed25519 manifest signatures (`sign_replication_manifest`) and pinned keys (`TrustedKeyStore`).
- **Experiment Provenance & Replay (`ExperimentRegistry`):** Persists Python/package metadata, code fingerprints, seeds, dataset-to-pattern-to-model lineage, stale-evidence flags, and deterministic replay verification in local SQLite WAL storage.

---

## 3. Empirical Evaluation (`seed=42`, Python `3.14.3`)

1. **Leakage Prevention & Temporal Motif Transfer:**
   - Across `5` planted contamination modes (`target_proxy`, `future_col`, `row_overlap`, `group_overlap`, `prefit_scaler`) plus clean negative controls, `LeakageAuditor` caught `5/5` leaks with `0` false alarms.
   - In walk-forward cross-plant sensor classification (`140` unaligned windows), fold-isolated `TemporalPatternDetector` motif transfer raised accuracy from `0.6957` to `0.9739` (`+0.2783`, 95% CI `[+0.0572, +0.4993]`, Nadeau–Bengio `p = 0.025021`, `PR-AUC: 0.8501 → 0.9942`, `Brier: 0.1917 → 0.0301`), while per-sample deterministic noise features degraded accuracy (`0.6696`, `inconclusive`).
2. **Multiple-Testing Suppression & Honest Neutral Results:**
   - Under `552` Pearson/Spearman tests (`24` columns, `20` pure noise), Benjamini–Hochberg gating achieved `Precision = 1.0`, `Recall = 1.0`, `FDR = 0.0`.
   - On `UCI Diabetes` (`23` candidates under BH batch transfer FDR), `0/23` spurious improvements were promoted (`poly_rmse = 57.8634`). On `UCI Breast Cancer` partitioned reuse (`Brier: 0.0417 → 0.0409`) and `UCI Digits` 5-class classification (`PR-AUC: 0.9993 → 0.9997`), VeriPattern conservatively reported `neutral`.
3. **Competitive Model Baselines (`UCI Wine`, 5-Fold Stratified CV):**
   - Plain `LogisticRegression` achieved `0.9833` accuracy (`Macro-F1: 0.9829`, `143.02 ms`, `90.48 KB`), `RandomForestClassifier` `0.9775`, `PyTorchTabularClassifier` `0.9721`, `LightGBM` `0.9606`, `XGBoost` `0.9549`, and `VeriPattern + LogisticRegression` `0.9833` (`Macro-F1: 0.9834`, `16,483.08 ms`, `1,126.59 KB`). We transparently report that on low-dimensional linearly separable tabular datasets, simple linear baselines already suffice without discovery latency overhead.
4. **External Multi-Repository Replication:**
   - Structural AST loop patterns discovered in CPython `asyncio`, externally replicated on CPython `email`, achieved `INDEPENDENCE_VERIFIED` and located `2` matching structures across `15` modules in `src/veripattern/`.

---

## 4. Availability & License

VeriPattern is open source under the **Apache License 2.0**, distributed as `veripattern` on PyPI with full backward-compatible legacy `upi` deprecation shims and typed TypeScript client (`@veripattern/sdk`).
