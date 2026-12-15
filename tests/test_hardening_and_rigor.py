"""Comprehensive tests for validation rigor, applicability, drift, audio/tree-sitter/cross-modal, mocked Postgres/RemoteRegistry, and full benchmarks."""

from __future__ import annotations

import json
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from veripattern.benchmarks import run_all_benchmarks
from veripattern.core.models import (
    ApplicabilityProfile,
    ContextSpec,
    Modality,
    PatternDefinition,
    PatternFamily,
    PatternPack,
    StructureSpec,
)
from veripattern.matching.engine import MatchResult
from veripattern.packs.manager import RemoteRegistryClient
from veripattern.sdk import PatternEngine
from veripattern.storage.duckdb_backend import DuckDBAnalyticalStorageBackend
from veripattern.storage.postgres_backend import PostgreSQLStorageBackend


def test_real_validation_gates_and_temporal_leakage_and_recalibration():
    rng = np.random.default_rng(7)
    eng = PatternEngine(":memory:")

    # Non-monotonic timestamps trigger temporal leakage guard
    df_leaked = pd.DataFrame(
        {
            "timestamp": ["2026-01-03", "2026-01-01", "2026-01-02"] * 10,
            "a": np.arange(30, dtype=float),
            "b": np.arange(30, dtype=float) * 2.0,
        }
    )
    ds_leak = eng.ingest(df_leaked, modality=Modality.TABULAR, domain="ts_leak", dataset_id="ds-leak")
    pat = PatternDefinition(
        pattern_id="P-LEAK",
        name="Time-ordered association",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        structure=StructureSpec(attributes=["a", "b"]),
    )
    eng.register(pat)
    rec = eng.evaluate(pat, dataset=ds_leak, seed=7)
    assert rec.leakage_checks["temporal_order_respected"] is False
    assert "non_monotonic_temporal_order" in rec.failed_gates

    # Block-permutation test on time-series motif
    motif = np.sin(np.linspace(0, 2 * np.pi, 16)) * 3.0
    s1 = rng.normal(0, 0.1, 128)
    for pos in (16, 48, 80):
        s1[pos : pos + 16] += motif
    cands = eng.discover(eng.ingest(s1, modality=Modality.TIME_SERIES, domain="ind", dataset_id="ind-1"), window_size=16)
    mpat = next(c for c in cands if c.pattern.pattern_type == "time_series_motif")
    eng.register(mpat)

    s2 = rng.normal(0, 0.1, 128)
    s2[16:32] += motif
    s2[64:80] += motif
    r1 = eng.evaluate(mpat, dataset=eng.ingest(s2, modality=Modality.TIME_SERIES, domain="ind", dataset_id="ind-2"), seed=7)
    assert "p_value" in r1.metrics

    # Recalibration
    conf = eng.validation.recalibrate(mpat.pattern, [r1])
    assert "recalibration" in conf.calculation_notes


def test_applicability_enforcement_drift_and_composition_from_sequences():
    eng = PatternEngine(":memory:")
    pat = PatternDefinition(
        pattern_id="P-APP",
        name="Bounded Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="regime",
        context=ContextSpec(domain="finance", modality=Modality.TABULAR),
    )
    eng.register(pat)
    eng.storage.save_applicability(
        ApplicabilityProfile(
            pattern_id="P-APP",
            valid_domains=["finance"],
            valid_modalities=[Modality.TABULAR],
            required_features=["price", "volume"],
            numeric_bounds={"price": (1.0, 500.0)},
            min_sample_size=20,
            exclusions=["penny_stocks"],
        )
    )
    match = MatchResult(pattern=pat, strategy="hybrid", score=0.9, classification="contextually_applicable", applicable=True)
    res_fail = eng.evaluate_applicability([match], observation={"price": 1000.0}, domain="healthcare", sample_count=5)
    assert res_fail[0].applicable is False
    assert any("outside bounds" in w for w in res_fail[0].warnings)

    # Outcome & quality drift
    d_out = eng.drift.detect_outcome_drift(pat, baseline_effect=0.8, current_effect=-0.2)
    assert d_out.drift_detected is True
    d_qual = eng.drift.detect_quality_drift(0.01, 0.25)
    assert d_qual.drift_detected is True

    # Composition from sequences + repetition grammar
    pa = PatternDefinition(pattern_id="PA", name="A", pattern_family=PatternFamily.SEQUENTIAL, pattern_type="s", structure=StructureSpec(events=["login"]))
    pb = PatternDefinition(pattern_id="PB", name="B", pattern_family=PatternFamily.SEQUENTIAL, pattern_type="s", structure=StructureSpec(events=["lock"]))
    pa.lifecycle.verification_state = pat.lifecycle.verification_state.VERIFIED
    pb.lifecycle.verification_state = pat.lifecycle.verification_state.VERIFIED
    comp = eng.composition.compose_from_sequences(
        [pa, pb],
        [["login", "fail", "lock"], ["login", "lock"], ["ok"]],
        grammar="(PA+ -> PB)",
    )
    assert comp.evidence_supported is True
    assert comp.grammar_ast["steps"][0]["repeat"] == "+"


def test_audio_treesitter_dependency_cycle_and_cross_modal():
    eng = PatternEngine(":memory:")

    # Audio spectral + onset bursts
    t = np.linspace(0, 4 * np.pi, 128)
    audio = np.sin(t) * 0.1
    audio[32:48] += 5.0
    c_aud = eng.discover(eng.ingest(audio, modality=Modality.AUDIO, domain="acoustics"))
    aud_types = {c.pattern.pattern_type for c in c_aud}
    assert "acoustic_spectral_signature" in aud_types
    assert "acoustic_onset_burst" in aud_types

    # Software circular dependency + JS tree-sitter
    code_bundle = {
        "mod_a.py": "import mod_b\ndef f(): pass\n",
        "mod_b.py": "import mod_a\ndef g(): pass\n",
        "app.js": "function hello() { return 42; }\n",
    }
    c_code = eng.discover(eng.ingest(code_bundle, modality=Modality.CODE, domain="repo"))
    code_types = {c.pattern.pattern_type for c in c_code}
    assert "dependency_cycle" in code_types
    assert "multilang_ast_structure" in code_types

    # Cross-modal video-event + text-image
    vid = np.zeros((4, 8, 8))
    vid[2] = 5.0
    events = [["idle"], ["idle"], ["motion_alert"], ["idle"]]
    c_mm = eng.discover(eng.ingest({"video": vid, "sequential": events}, modality=Modality.MULTIMODAL, domain="cam"))
    assert any(c.pattern.pattern_type == "cross_modal_alignment" for c in c_mm)


def test_concurrent_sqlite_writes_and_mocked_postgres_and_remote_registry(monkeypatch):
    # Concurrent reads & writes on SQLiteStorageBackend
    eng = PatternEngine(":memory:")

    def _worker(i: int) -> str:
        p = PatternDefinition(
            pattern_id=f"P-CONC-{i}",
            name=f"Concurrent {i}",
            pattern_family=PatternFamily.STATISTICAL,
            pattern_type="conc",
        )
        eng.register(p)
        return eng.get_pattern(f"P-CONC-{i}").pattern_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(_worker, range(20)))
    assert len(ids) == 20

    # Mock psycopg2 for PostgreSQLStorageBackend + pgvector path
    executed_sql: list[str] = []

    class _MockCursor:
        def execute(self, sql, params=None):
            executed_sql.append(str(sql))

        def fetchone(self):
            return None

        def fetchall(self):
            return [("P1", 0.92)] if "upi_pattern_vectors" in executed_sql[-1] else []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _MockConn:
        def cursor(self):
            return _MockCursor()

        def commit(self):
            pass

    fake_pg = types.SimpleNamespace(connect=lambda dsn: _MockConn())
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)
    pg = PostgreSQLStorageBackend("postgresql://localhost/upi", enable_pgvector=True, embedding_dim=4)
    pg.upsert_embedding("P1", [0.1, 0.2, 0.3, 0.4])
    hits = pg.search_by_embedding([0.1, 0.2, 0.3, 0.4], limit=5)
    assert hits == [("P1", 0.92)]

    # DuckDB clear ImportError when missing
    try:
        DuckDBAnalyticalStorageBackend()
    except ImportError as exc:
        assert "duckdb" in str(exc)

    # Mock RemoteRegistryClient HTTP transport when httpx is available
    httpx = pytest.importorskip("httpx")
    pack = PatternPack(pack_id="remote.demo", name="Remote Demo", version="1.0.0")

    def _mock_get(url, headers=None, timeout=15.0):
        return httpx.Response(200, text=pack.model_dump_json(), request=httpx.Request("GET", url))

    def _mock_post(url, headers=None, content=None, timeout=15.0):
        return httpx.Response(201, text=json.dumps({"status": "published"}), request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "get", _mock_get)
    monkeypatch.setattr(httpx, "post", _mock_post)
    client = RemoteRegistryClient("https://registry.example.com", api_key="secret")
    assert client.fetch_pack("remote.demo").pack_id == "remote.demo"
    assert client.publish_pack(pack)["status"] == "published"


def test_extended_benchmark_quality_and_lifecycle():
    report = run_all_benchmarks(seed=42)
    ql = report["quality_and_lifecycle"]
    assert ql["discovery_precision"] == 1.0
    assert ql["discovery_recall"] == 1.0
    assert ql["false_discovery_rate"] == 0.0
    assert ql["peak_memory_kb"] > 0
    assert ql["drift_detection_delay_samples"] is not None
