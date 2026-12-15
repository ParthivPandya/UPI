"""Tests for cross-modal alignment, occurrence scanner, streaming, learned DNA, SHACL/Turtle, migrations, pack updates, and UI explorer."""

import numpy as np
import pytest

from veripattern.adapters.stream_and_ts import OptionalRiverDriftAdapter, compute_matrix_profile
from veripattern.core.migrations import migrate_envelope
from veripattern.core.models import Modality, PatternDefinition, PatternFamily, PatternReview
from veripattern.core.serialization import validate_shacl_optional
from veripattern.dna.similarity import IndustrialTemporalSimilarityAdapter, LearnedSimilarityScorer
from veripattern.sdk import PatternEngine
from veripattern.storage.sqlite_backend import SQLiteStorageBackend
from veripattern.ui import generate_explorer_html


def test_cross_modal_alignment_and_parallel_discovery():
    eng = PatternEngine(":memory:")
    sensor = np.array([0.1, 0.2, 5.0, 0.1, 5.2, 0.2, 5.1, 0.1])
    events = [["ok"], ["ok"], ["overheat", "alert"], ["ok"], ["overheat", "alert"], ["ok"], ["overheat", "alert"], ["ok"]]
    ds_mm = eng.ingest({"sensor": sensor, "sequential": events}, modality=Modality.MULTIMODAL, domain="factory")
    cands = eng.discover(ds_mm, parallel=True)
    assert any(c.pattern.pattern_type == "cross_modal_alignment" for c in cands)


def test_executable_occurrence_scanner_and_rest_endpoint():
    rng = np.random.default_rng(42)
    eng = PatternEngine(":memory:")
    motif = np.sin(np.linspace(0, 2 * np.pi, 16)) * 2.5
    s1 = rng.normal(0, 0.1, 100)
    s1[20:36] += motif
    s1[60:76] += motif
    cands = eng.discover(eng.ingest(s1, modality=Modality.TIME_SERIES, domain="ind"))
    motif_pat = next(c.pattern for c in cands if c.pattern.pattern_type == "time_series_motif")
    eng.register(motif_pat)

    s2 = rng.normal(0, 0.1, 90)
    s2[15:31] += motif
    s2[50:66] += motif
    ds2 = eng.ingest(s2, modality=Modality.TIME_SERIES, domain="ind")
    occs = eng.find_occurrences(motif_pat.pattern_id, ds2)
    assert len(occs) >= 2
    assert eng.storage.count_occurrences(motif_pat.pattern_id) >= len(occs)

    # Also test REST API /occurrences/scan when [api] extra is installed
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from veripattern.api.app import create_app

    app = create_app(eng, allow_unauthenticated_local=True)
    client = TestClient(app)
    res = client.post(
        "/occurrences/scan",
        json={"pattern_id": motif_pat.pattern_id, "data": s2.tolist(), "modality": "time_series", "domain": "ind"},
    )
    assert res.status_code == 200
    assert res.json()["found_count"] >= 2


def test_streaming_discovery_and_stream_adapters():
    eng = PatternEngine(":memory:")
    batches = eng.ingestion.ingest_stream(
        iter([["a", "b", "c"], ["a", "b", "c"], ["a", "b", "d"], ["a", "b", "c"]]),
        batch_size=2,
        modality=Modality.SEQUENTIAL,
        domain="stream_dom",
    )
    discovered_batches = list(eng.discovery.discover_stream(batches, storage=eng.storage, min_support=0.5))
    assert len(discovered_batches) == 2
    assert any(len(b) > 0 for b in discovered_batches)

    adwin = OptionalRiverDriftAdapter()
    for _ in range(15):
        adwin.update(0.0)
    for _ in range(15):
        adwin.update(10.0)
    assert adwin.update(10.0) is True

    mp = compute_matrix_profile(np.sin(np.linspace(0, 4 * np.pi, 64)), window_size=8)
    assert len(mp) > 10


def test_learned_dna_similarity_shacl_turtle_and_migrations():
    eng = PatternEngine(":memory:")
    p1 = PatternDefinition(pattern_id="P1", name="Motif 1", pattern_family=PatternFamily.TEMPORAL, pattern_type="motif")
    p2 = PatternDefinition(pattern_id="P2", name="Motif 2", pattern_family=PatternFamily.TEMPORAL, pattern_type="motif")
    p3 = PatternDefinition(pattern_id="P3", name="Graph 1", pattern_family=PatternFamily.STRUCTURAL, pattern_type="graph")
    eng.register(p1)
    eng.register(p2)
    eng.register(p3)

    c12 = eng.compare_dna(p1, p2)
    c13 = eng.compare_dna(p1, p3)
    scorer = LearnedSimilarityScorer().fit([c12, c13], [1, 0])
    assert scorer.score(c12) >= scorer.score(c13)
    assert "temporal" in IndustrialTemporalSimilarityAdapter().dimension_weights()

    # Turtle & SHACL
    ttl = eng.export_rdf_turtle("P1")
    shacl = eng.export_shacl_turtle("P1")
    assert "vp:PatternDefinition" in ttl
    assert "sh:NodeShape" in shacl
    ok, _ = validate_shacl_optional(p1)
    assert ok is True

    # Schema migration 1.0.0 -> 1.1.0
    migrated = migrate_envelope(p1.model_dump(mode="json"), target_version="1.1.0")
    assert migrated["envelope_version"] == "1.1.0"
    assert migrated["metadata"]["migrated_from"] == "1.0.0"


def test_pack_update_reviews_explorer_and_encryption_hook(tmp_path):
    eng = PatternEngine(":memory:")
    p1 = PatternDefinition(pattern_id="P-UP-1", name="Pattern v1", pattern_family=PatternFamily.STATISTICAL, pattern_type="t")
    reg_dir = tmp_path / "reg"

    pack_v1 = eng.packs.create_pack("demo.pack", "Demo", [p1], version="1.0.0")
    pack_v1.reviews.append(PatternReview(reviewer="alice", rating=5, comment="Solid replication"))
    eng.packs.publish_to_directory(pack_v1, reg_dir, allow_unsigned_local=True)
    eng.packs.install_pack(pack_v1, eng.storage, allow_unsigned_local=True)

    p1_v2 = p1.model_copy(update={"name": "Pattern v2"})
    pack_v2 = eng.packs.create_pack("demo.pack", "Demo", [p1_v2], version="1.1.0")
    eng.packs.publish_to_directory(pack_v2, reg_dir, allow_unsigned_local=True)

    updated, msg = eng.packs.update_pack("demo.pack", reg_dir, eng.storage, allow_unsigned_local=True)
    assert updated is True, msg
    assert eng.get_pattern("P-UP-1").name == "Pattern v2"

    html_path = generate_explorer_html(eng, tmp_path / "explorer.html")
    assert html_path.exists()
    assert "Pattern v2" in html_path.read_text(encoding="utf-8")

    # Encryption hook without sqlcipher3 raises clear ImportError
    try:
        SQLiteStorageBackend(tmp_path / "enc.db", encryption_key="secret")
    except ImportError as exc:
        assert "sqlcipher3" in str(exc)
