"""Scale and memory profiling regression tests for large tabular inputs and decoupled storage."""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pandas as pd

import veripattern
from veripattern.core.models import PatternDefinition, PatternFamily, PatternOccurrence
from veripattern.storage.sqlite_backend import SQLiteStorageBackend


def test_leakage_audit_and_analyze_scale_5000_rows():
    rng = np.random.default_rng(101)
    X = rng.normal(0.0, 1.0, size=(5000, 20))
    df = pd.DataFrame(X, columns=[f"sensor_{i}" for i in range(20)])
    df["target_flag"] = (df["sensor_0"] + 0.5 * df["sensor_1"] > 0.0).astype(int)

    tracemalloc.start()
    t0 = time.perf_counter()
    rep = veripattern.analyze(
        df,
        target="target_flag",
        domain="scale_tabular",
        non_temporal=True,
        independent_entities=True,
        n_splits=3,
        seed=101,
    )
    elapsed_s = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert rep.sample_count == 5000
    assert rep.leakage_report.has_failures is False
    assert peak_bytes < 100 * 1024 * 1024  # Strictly under 100 MB heap for 5000x20 matrix
    assert elapsed_s < 45.0


def test_decoupled_sqlite_wal_10000_occurrences_scale(tmp_path):
    store = SQLiteStorageBackend(tmp_path / "scale.db")
    pat = PatternDefinition(
        pattern_id="P-SCALE-10K",
        name="10k Scale Motif",
        pattern_family=PatternFamily.TEMPORAL,
        pattern_type="time_series_motif",
    )
    store.save_pattern(pat)
    occs = [
        PatternOccurrence(
            pattern_id="P-SCALE-10K",
            dataset_id="scale-ds",
            location={"idx": i},
            match_score=0.5 + 0.001 * (i % 500),
        )
        for i in range(10000)
    ]
    t0 = time.perf_counter()
    inserted = store.add_occurrences(occs)
    elapsed_s = time.perf_counter() - t0
    assert inserted == 10000
    assert store.count_occurrences("P-SCALE-10K") == 10000
    assert len(store.list_occurrences("P-SCALE-10K", limit=50, offset=500)) == 50
    assert elapsed_s < 10.0
    store.close()
