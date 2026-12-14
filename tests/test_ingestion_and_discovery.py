"""Tests for Universal Data Ingestion and Pluggable Pattern Discovery across modalities."""

import numpy as np
import pandas as pd

from veripattern.core.models import DiscoveryState, Modality, VerificationState
from veripattern.sdk.engine import PatternEngine


def test_ingestion_pii_redaction_and_streaming():
    eng = PatternEngine(":memory:")
    df = pd.DataFrame(
        {
            "user_email": ["alice@example.com", "bob@example.org", "alice@example.com"],
            "score": [10.0, np.nan, 30.0],
        }
    )
    ds = eng.ingest(df, modality=Modality.TABULAR, domain="hr", redact_pii=True)
    assert ds.pii_redacted is True
    assert "[REDACTED_EMAIL]" in ds.data["user_email"].iloc[0]
    assert ds.quality.missing_values == 1
    assert ds.data["score"].isna().sum() == 0

    batches = list(eng.ingestion.ingest_stream(iter([["a", "b"], ["a", "b"], ["c", "d"]]), batch_size=2))
    assert len(batches) == 2


def test_discovery_across_six_modalities_and_novelty():
    rng = np.random.default_rng(7)
    eng = PatternEngine(":memory:")

    # 1. Tabular
    x = rng.normal(0, 1, 60)
    df = pd.DataFrame({"x": x, "y": 3.0 * x + rng.normal(0, 0.1, 60)})
    c_tab = eng.discover(eng.ingest(df, modality=Modality.TABULAR, domain="d1"))
    assert any(c.pattern.pattern_type == "bivariate_association" for c in c_tab)
    assert all(c.is_novel for c in c_tab)
    assert all(c.pattern.pattern_id.startswith("VP-NOVEL") for c in c_tab)
    assert all(c.pattern.lifecycle.discovery_state == DiscoveryState.PROVISIONAL for c in c_tab)
    assert all(c.pattern.lifecycle.verification_state == VerificationState.UNVERIFIED for c in c_tab)

    # 2. Time-series
    sig = rng.normal(0, 0.1, 120)
    motif = np.sin(np.linspace(0, 2 * np.pi, 16)) * 2.0
    sig[10:26] += motif
    sig[60:76] += motif
    c_ts = eng.discover(eng.ingest(sig, modality=Modality.TIME_SERIES, domain="d2"), window_size=16)
    assert any(c.pattern.pattern_type == "time_series_motif" for c in c_ts)

    # 3. Sequential
    seqs = [["start", "check", "ok"], ["start", "check", "ok"], ["start", "err", "retry"]]
    c_seq = eng.discover(eng.ingest(seqs, modality=Modality.SEQUENTIAL, domain="d3"), min_support=0.5)
    assert any(c.pattern.pattern_type == "frequent_subsequence" for c in c_seq)

    # 4. Graph
    edges = [("a", "b"), ("b", "c"), ("c", "a"), ("a", "d"), ("a", "e"), ("a", "f")]
    c_grf = eng.discover(eng.ingest(edges, modality=Modality.GRAPH, domain="d4"))
    assert any(c.pattern.pattern_type == "triangle_motif" for c in c_grf)

    # 5. Text (corpus where 'pattern' and 'discovery' co-occur above background rate)
    docs = [
        "pattern discovery engine validates evidence",
        "pattern discovery engine stores provenance",
        "pattern discovery engine checks drift",
        "weather forecast predicts rain tomorrow",
        "grocery store sells fresh apples",
        "mountain trail has steep elevation",
    ]
    c_txt = eng.discover(eng.ingest(docs, modality=Modality.TEXT, domain="d5"))
    assert any(c.pattern.pattern_type == "concept_cooccurrence" for c in c_txt)

    # 6. Code AST
    code = "def f(xs):\n  for i in xs:\n    for j in xs:\n      pass\n  try:\n    return 1\n  except Exception:\n    return 0\n"
    c_ast = eng.discover(eng.ingest(code, modality=Modality.CODE, domain="d6"))
    types = {c.pattern.pattern_type for c in c_ast}
    assert "ast_broad_except" in types and "ast_nested_loop" in types
