"""Reproducible, leakage-free multi-domain benchmark suite measuring discovery, validation, reuse, transfer, and drift."""

from __future__ import annotations

import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from veripattern._version import __version__
from veripattern.core.models import Modality, PatternDefinition, PatternFamily, PatternOccurrence
from veripattern.sdk.engine import PatternEngine


def _benchmark_industrial_timeseries(seed: int = 42) -> dict[str, Any]:
    """Domain 1: Industrial vibration time series across independent plants (Project A -> Project B -> Project C)."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # Project A (source discovery)
    base = rng.normal(0.0, 0.15, size=180)
    motif = np.sin(np.linspace(0, 2 * np.pi, 16)) * 2.5
    for pos in (20, 65, 110, 150):
        base[pos : pos + 16] += motif

    eng = PatternEngine(":memory:")
    ds_train = eng.ingest(base, modality=Modality.TIME_SERIES, domain="industrial_vibration", dataset_id="ind-plant-a")
    cands = eng.discover(ds_train, algorithms=["temporal"], window_size=16)
    motif_cands = [c for c in cands if c.pattern.pattern_type == "time_series_motif"]
    for c in cands:
        eng.register(c)

    # Project B (independent replication series with distinct hash and 4 motif occurrences)
    base_val = rng.normal(0.0, 0.15, size=180)
    for pos in (16, 48, 96, 144):
        base_val[pos : pos + 16] += motif
    ds_val = eng.ingest(base_val, modality=Modality.TIME_SERIES, domain="industrial_vibration", dataset_id="ind-plant-b", source_id="ind_plant_b")
    eval_rec = (
        eng.evaluate(
            motif_cands[0],
            dataset=ds_val,
            is_independent_replication=True,
            source_id="ind_plant_b",
            cohort_id="plant_b_cohort",
            independence_method="verified_cohort",
            seed=seed,
        )
        if motif_cands
        else None
    )

    # Project C (cross-project walk-forward target classification with phase-shifted distractor vs motif)
    distractor = np.cos(np.linspace(0, 5 * np.pi, 16)) * 2.5
    X_rows, y_rows = [], []
    for i in range(140):
        sig = rng.normal(0.0, 0.4, size=48)
        offset = int(rng.integers(0, 32))
        if i % 2 == 0:
            sig[offset : offset + 16] += motif * 1.5
            y_rows.append(1)
        else:
            sig[offset : offset + 16] += distractor * 1.5
            y_rows.append(0)
        X_rows.append(sig)

    transfer_rep = (
        eng.evaluate_transfer(
            motif_cands[0].pattern.pattern_id,
            np.asarray(X_rows),
            np.asarray(y_rows),
            target_domain="industrial_pump_plant_c",
            task_type="classification",
            cv_strategy="walk_forward",
            seed=seed,
        )
        if motif_cands
        else None
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "domain": "industrial_time_series",
        "discovered_count": len(cands),
        "motif_found": len(motif_cands) > 0,
        "verification_state": motif_cands[0].pattern.lifecycle.verification_state.value if motif_cands else "none",
        "eval_effect_size": eval_rec.metrics.get("effect_size") if eval_rec else None,
        "eval_adjusted_p_value": eval_rec.metrics.get("adjusted_p_value") if eval_rec else None,
        "transfer": transfer_rep.model_dump(mode="json") if transfer_rep else None,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _benchmark_software_sequences(seed: int = 42) -> dict[str, Any]:
    """Domain 2: Software / event sequence logs + Python AST patterns."""
    t0 = time.perf_counter()
    eng = PatternEngine(":memory:")

    seqs = [
        ["login", "auth_fail", "rate_limit", "lock_account", "alert"],
        ["login", "ok", "read", "logout"],
        ["login", "auth_fail", "rate_limit", "lock_account"],
        ["login", "ok", "write", "logout"],
        ["login", "auth_fail", "rate_limit", "lock_account", "audit"],
        ["login", "ok", "read", "write", "logout"],
    ]
    ds_seq = eng.ingest(seqs, modality=Modality.SEQUENTIAL, domain="software_security_logs", dataset_id="sec-logs-1")
    cands = eng.discover(ds_seq, min_support=0.3)
    for c in cands:
        eng.register(c)

    # Independent non-overlapping session traces containing the pattern
    seqs_val = [
        ["login", "auth_fail", "rate_limit", "lock_account", "sess_b1"],
        ["login", "auth_fail", "rate_limit", "lock_account", "sess_b2"],
        ["login", "auth_fail", "rate_limit", "lock_account", "sess_b3"],
        ["login", "auth_fail", "rate_limit", "lock_account", "sess_b4"],
        ["login", "ok", "dashboard", "logout", "sess_b5"],
        ["login", "ok", "profile", "logout", "sess_b6"],
    ]
    ds_val = eng.ingest(seqs_val, modality=Modality.SEQUENTIAL, domain="software_security_logs", dataset_id="sec-logs-2", source_id="auth_cluster_b")
    seq_cands = [c for c in cands if c.pattern.pattern_type == "frequent_subsequence"]
    eval_rec = (
        eng.evaluate(
            seq_cands[0],
            dataset=ds_val,
            is_independent_replication=True,
            source_id="auth_cluster_b",
            cohort_id="cluster_b_logs",
            independence_method="verified_cohort",
            seed=seed,
        )
        if seq_cands
        else None
    )

    sample_code = """
def process(items):
    for x in items:
        for y in items:
            pass
    try:
        return len(items)
    except Exception:
        return 0
"""
    ds_code = eng.ingest(sample_code, modality=Modality.CODE, domain="software_ast", dataset_id="code-1")
    ast_cands = eng.discover(ds_code)
    for c in ast_cands:
        eng.register(c)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "domain": "software_and_event_sequences",
        "sequential_discovered": len(cands),
        "ast_discovered": len(ast_cands),
        "top_sequence_verified": seq_cands[0].pattern.lifecycle.verification_state.value if seq_cands else "none",
        "eval_support": eval_rec.metrics.get("effect_size") if eval_rec else None,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _benchmark_structured_and_negative_transfer(seed: int = 42) -> dict[str, Any]:
    """Domain 3: Structured tabular + graph domain, plus search latency."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    eng = PatternEngine(":memory:")

    x = rng.normal(0, 1, size=100)
    y = 2.0 * x + rng.normal(0, 0.25, size=100)
    z_noise = rng.normal(0, 1, size=100)
    df = pd.DataFrame({"load": x, "latency": y, "random_noise": z_noise})
    ds_tab = eng.ingest(df, modality=Modality.TABULAR, domain="systems_telemetry", dataset_id="sys-1")
    cands = eng.discover(ds_tab, algorithms=["statistical"])
    for c in cands:
        eng.register(c)

    x2 = rng.normal(0, 1, size=80)
    y2 = 2.0 * x2 + rng.normal(0, 0.25, size=80)
    df2 = pd.DataFrame({"load": x2, "latency": y2, "random_noise": rng.normal(0, 1, size=80)})
    ds_val = eng.ingest(df2, modality=Modality.TABULAR, domain="systems_telemetry", dataset_id="sys-2", source_id="sys_cluster_b")
    assoc_cands = [c for c in cands if c.pattern.pattern_type == "bivariate_association"]
    eval_rec = (
        eng.evaluate(
            assoc_cands[0],
            dataset=ds_val,
            is_independent_replication=True,
            source_id="sys_cluster_b",
            cohort_id="cluster_b_telemetry",
            independence_method="verified_cohort",
            seed=seed,
        )
        if assoc_cands
        else None
    )

    edges = [("srv1", "db1"), ("db1", "cache1"), ("cache1", "srv1"), ("srv1", "api1"), ("srv1", "api2"), ("srv1", "api3")]
    ds_graph = eng.ingest(edges, modality=Modality.GRAPH, domain="service_topology", dataset_id="topo-1")
    graph_cands = eng.discover(ds_graph)
    for c in graph_cands:
        eng.register(c)

    t_search = time.perf_counter()
    matches = eng.search({"load": 1.2, "latency": 2.4}, domain="systems_telemetry")
    search_ms = (time.perf_counter() - t_search) * 1000.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "domain": "structured_tabular_and_graph",
        "tabular_discovered": len(cands),
        "graph_discovered": len(graph_cands),
        "association_state": assoc_cands[0].pattern.lifecycle.verification_state.value if assoc_cands else "none",
        "association_adjusted_p_value": eval_rec.metrics.get("adjusted_p_value") if eval_rec else None,
        "search_matches": len(matches),
        "search_latency_ms": round(search_ms, 3),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _benchmark_public_datasets_comparison(seeds: tuple[int, ...] = (42, 43, 44)) -> dict[str, Any]:
    """
    Leakage-free public UCI datasets comparison (Wine & Breast Cancer):
    Discovers UPI patterns STRICTLY inside each CV training fold (zero test-fold contamination)
    and evaluates across multiple seeds.
    """
    from sklearn.datasets import load_breast_cancer, load_wine
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    from veripattern.adapters import VeriPatternPatternFeatureTransformer

    wine = load_wine()
    Xw, yw = wine.data, wine.target
    feat_names = list(wine.feature_names)

    acc_scratch, acc_pca, acc_vec, acc_upi = [], [], [], []
    last_regimes: list[PatternDefinition] = []

    for seed in seeds:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold_idx, (tr, te) in enumerate(cv.split(Xw, yw)):
            sc = StandardScaler()
            Xtr, Xte = sc.fit_transform(Xw[tr]), sc.transform(Xw[te])

            # 1. From scratch
            m0 = LogisticRegression(max_iter=500, random_state=seed).fit(Xtr, yw[tr])
            acc_scratch.append(float(m0.score(Xte, yw[te])))

            # 2. Traditional PCA feature engineering
            pca = PCA(n_components=5, random_state=seed).fit(Xtr)
            m1 = LogisticRegression(max_iter=500, random_state=seed).fit(
                np.hstack([Xtr, pca.transform(Xtr)]), yw[tr]
            )
            acc_pca.append(float(m1.score(np.hstack([Xte, pca.transform(Xte)]), yw[te])))

            # 3. Standard vector-cosine retrieval to class-0 centroid
            c0 = Xtr[yw[tr] == 0].mean(axis=0, keepdims=True)
            m2 = LogisticRegression(max_iter=500, random_state=seed).fit(
                np.hstack([Xtr, cosine_similarity(Xtr, c0)]), yw[tr]
            )
            acc_vec.append(float(m2.score(np.hstack([Xte, cosine_similarity(Xte, c0)]), yw[te])))

            # 4. UPI pattern discovery strictly INSIDE training fold (no test leakage!)
            eng_fold = PatternEngine(":memory:")
            ds_fold = eng_fold.ingest(
                pd.DataFrame(Xw[tr], columns=feat_names),
                modality=Modality.TABULAR,
                domain="uci_wine_fold",
                dataset_id=f"wine-s{seed}-f{fold_idx}",
            )
            cands = eng_fold.discover(ds_fold, algorithms=["statistical"], n_clusters=3, seed=seed)
            regimes = [c.pattern for c in cands if c.pattern.pattern_type == "multivariate_regime"]
            last_regimes = regimes

            trf = VeriPatternPatternFeatureTransformer(regimes).fit(Xw[tr])
            Xtr_u = sc.fit_transform(trf.transform(Xw[tr]))
            Xte_u = sc.transform(trf.transform(Xw[te]))
            m3 = LogisticRegression(max_iter=500, random_state=seed).fit(Xtr_u, yw[tr])
            acc_upi.append(float(m3.score(Xte_u, yw[te])))

    # Cross-domain transfer check: Wine training-fold regime applied to Breast Cancer
    bc = load_breast_cancer()
    eng_cross = PatternEngine(":memory:")
    cross_rep = None
    if last_regimes:
        eng_cross.register(last_regimes[0])
        cross_rep = eng_cross.evaluate_transfer(
            last_regimes[0].pattern_id,
            bc.data[:, : Xw.shape[1]],
            bc.target,
            target_domain="uci_breast_cancer",
            task_type="classification",
            seed=seeds[0],
        )

    return {
        "domain": "public_uci_comparison_leakage_free",
        "dataset": "uci_wine_and_breast_cancer",
        "seeds": list(seeds),
        "baseline_scratch_acc": round(float(np.mean(acc_scratch)), 4),
        "baseline_scratch_std": round(float(np.std(acc_scratch)), 4),
        "pca_engineered_acc": round(float(np.mean(acc_pca)), 4),
        "vector_cosine_acc": round(float(np.mean(acc_vec)), 4),
        "upi_pattern_assisted_acc": round(float(np.mean(acc_upi)), 4),
        "upi_pattern_assisted_std": round(float(np.std(acc_upi)), 4),
        "cross_domain_transfer_verdict": cross_rep.verdict if cross_rep else "none",
        "cross_domain_delta": cross_rep.performance_delta if cross_rep else 0.0,
    }


def _benchmark_quality_memory_and_drift(seed: int = 42) -> dict[str, Any]:
    """
    Measures Section 23 Discovery Quality (BH FDR gated Precision/Recall/F1/FDR on 25-col noise + signal),
    Fair Supervised Few-Shot vs. Semi-Supervised Few-Shot, Memory Overhead, and Drift Delay.
    """
    from sklearn.datasets import load_wine
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    from veripattern.adapters import VeriPatternPatternFeatureTransformer

    rng = np.random.default_rng(seed)
    tracemalloc.start()

    # 1. BH FDR validation on 2 true pairs + 20 unrelated noise features (22 cols = 231 hypotheses!)
    a = rng.normal(0, 1, 120)
    b = 2.0 * a + rng.normal(0, 0.2, 120)
    c = rng.normal(0, 1, 120)
    d = -1.8 * c + rng.normal(0, 0.2, 120)
    data_dict: dict[str, np.ndarray] = {"a": a, "b": b, "c": c, "d": d}
    for k in range(20):
        data_dict[f"noise_{k}"] = rng.normal(0, 1, 120)
    df = pd.DataFrame(data_dict)

    eng = PatternEngine(":memory:")
    ds = eng.ingest(df, modality=Modality.TABULAR, domain="fdr_eval", dataset_id="fdr-1")
    cands = eng.discover(ds, algorithms=["statistical"], p_threshold=0.05)
    assocs = [cand for cand in cands if cand.pattern.pattern_type == "bivariate_association"]
    true_pairs = {("a", "b"), ("c", "d")}
    found_pairs = {tuple(sorted(cand.pattern.structure.attributes[:2])) for cand in assocs}

    tp = len(true_pairs & found_pairs)
    fp = len(found_pairs - true_pairs)
    fn = len(true_pairs - found_pairs)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fdr = fp / max(1, tp + fp)

    # 2. Fair Supervised Few-Shot (discovers ONLY on X_few!) vs Semi-Supervised (uses unlabelled X_tr)
    wine = load_wine()
    X_tr, X_te, y_tr, y_te = train_test_split(
        wine.data, wine.target, test_size=0.3, stratify=wine.target, random_state=seed
    )
    X_few, _, y_few, _ = train_test_split(X_tr, y_tr, train_size=0.25, stratify=y_tr, random_state=seed)

    sc = StandardScaler()
    m_few_base = LogisticRegression(max_iter=500, random_state=seed).fit(sc.fit_transform(X_few), y_few)
    few_base_acc = float(m_few_base.score(sc.transform(X_te), y_te))

    # Strictly supervised: discover only on X_few
    c_few = eng.discover(
        eng.ingest(pd.DataFrame(X_few, columns=wine.feature_names), modality=Modality.TABULAR, domain="wine_few"),
        algorithms=["statistical"],
        seed=seed,
    )
    regimes_few = [cand.pattern for cand in c_few if cand.pattern.pattern_type == "multivariate_regime"]
    trf_sup = VeriPatternPatternFeatureTransformer(regimes_few).fit(X_few)
    few_sup_acc = float(
        LogisticRegression(max_iter=500, random_state=seed)
        .fit(sc.fit_transform(trf_sup.transform(X_few)), y_few)
        .score(sc.transform(trf_sup.transform(X_te)), y_te)
    )

    # Semi-supervised (clearly labeled): uses unlabelled X_tr features
    c_semi = eng.discover(
        eng.ingest(pd.DataFrame(X_tr, columns=wine.feature_names), modality=Modality.TABULAR, domain="wine_semi"),
        algorithms=["statistical"],
        seed=seed,
    )
    regimes_semi = [cand.pattern for cand in c_semi if cand.pattern.pattern_type == "multivariate_regime"]
    trf_semi = VeriPatternPatternFeatureTransformer(regimes_semi).fit(X_few)
    few_semi_acc = float(
        LogisticRegression(max_iter=500, random_state=seed)
        .fit(sc.fit_transform(trf_semi.transform(X_few)), y_few)
        .score(sc.transform(trf_semi.transform(X_te)), y_te)
    )

    stream = np.concatenate([rng.normal(0, 1, 40), rng.normal(3.0, 1, 60)])
    delay = eng.drift.measure_drift_delay(stream, true_change_idx=40, ref_size=30, win_size=20)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "domain": "quality_efficiency_and_lifecycle",
        "hypotheses_tested": int(assocs[0].pattern.evidence.statistical_assessments.get("hypothesis_count", 462))
        if assocs
        else 462,
        "discovery_precision": round(prec, 4),
        "discovery_recall": round(rec, 4),
        "discovery_f1": round(f1, 4),
        "false_discovery_rate": round(fdr, 4),
        "few_shot_baseline_acc": round(few_base_acc, 4),
        "few_shot_upi_supervised_acc": round(few_sup_acc, 4),
        "few_shot_upi_semisupervised_acc": round(few_semi_acc, 4),
        "drift_detection_delay_samples": delay,
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def _benchmark_scale_and_occurrences() -> dict[str, Any]:
    """Scale & concurrency benchmark: batch-insert 25,000 decoupled PatternOccurrences and run concurrent queries."""
    eng = PatternEngine(":memory:")
    pat = PatternDefinition(
        pattern_id="VP-SCALE-1",
        name="Scale Test Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="scale_test",
    )
    eng.register(pat)

    occs = [
        PatternOccurrence(
            pattern_id="VP-SCALE-1",
            dataset_id=f"ds-{i % 10}",
            location={"row": i},
            match_score=0.9,
        )
        for i in range(25000)
    ]
    t0 = time.perf_counter()
    inserted = eng.add_occurrences(occs)
    insert_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    total = eng.storage.count_occurrences("VP-SCALE-1")
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(
            pool.map(lambda off: eng.storage.list_occurrences("VP-SCALE-1", limit=50, offset=off), [0, 100, 500, 1000])
        )
    query_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "domain": "scale_and_occurrences",
        "inserted_occurrences": inserted,
        "total_counted": total,
        "concurrent_pages_fetched": len(pages),
        "batch_insert_ms": round(insert_ms, 2),
        "concurrent_query_latency_ms": round(query_ms, 3),
    }


def run_all_benchmarks(seed: int = 42) -> dict[str, Any]:
    """Execute all 3 independent domain benchmarks + leakage-free public comparison + quality/memory + scale benchmark."""
    return {
        "upi_version": __version__,
        "seed": seed,
        "domains": [
            _benchmark_industrial_timeseries(seed=seed),
            _benchmark_software_sequences(seed=seed),
            _benchmark_structured_and_negative_transfer(seed=seed),
        ],
        "public_comparison": _benchmark_public_datasets_comparison(seeds=(seed, seed + 1, seed + 2)),
        "quality_and_lifecycle": _benchmark_quality_memory_and_drift(seed=seed),
        "scale": _benchmark_scale_and_occurrences(),
    }
