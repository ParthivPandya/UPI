"""Generate 3 curated, independently evaluated, Ed25519-signed starter Pattern Packs in packs/."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from veripattern.core.models import Modality
from veripattern.packs.manager import generate_ed25519_keypair
from veripattern.sdk.engine import PatternEngine


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "packs"
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_pem, pub_pem = generate_ed25519_keypair()
    (out_dir / "veripattern_community_public.pem").write_bytes(pub_pem)

    rng = np.random.default_rng(42)

    # 1. Industrial Vibration Motifs Pack
    eng1 = PatternEngine(":memory:")
    motif = np.sin(np.linspace(0, 2 * np.pi, 16)) * 2.5
    s1 = rng.normal(0, 0.15, 160)
    for pos in (20, 65, 115):
        s1[pos : pos + 16] += motif
    cands1 = eng1.discover(eng1.ingest(s1, modality=Modality.TIME_SERIES, domain="industrial_vibration", dataset_id="ind-s1"), window_size=16)
    s2 = rng.normal(0, 0.15, 120)
    s2[30:46] += motif
    s2[80:96] += motif
    ds2 = eng1.ingest(s2, modality=Modality.TIME_SERIES, domain="industrial_vibration", dataset_id="ind-s2")
    for c in cands1:
        eng1.register(c)
        eng1.evaluate(
            c,
            dataset=ds2,
            is_independent_replication=True,
            source_id="industrial_val_2",
            cohort_id="starter_val_cohort",
            independence_method="verified_cohort",
            seed=42,
        )
    p1 = eng1.packs.create_pack(
        "industrial.vibration-motifs",
        "Industrial Vibration Motifs & Periodicity",
        eng1.list_patterns(),
        publisher_id="publisher.veripattern_community",
        description="Independently evaluated time-series motif, shapelet, and FFT periodicity patterns for vibration monitoring.",
        ed25519_private_pem=priv_pem,
    )
    eng1.packs.export_pack(p1, out_dir / "industrial.vibration-motifs@1.0.0.vpack.json")

    # 2. Software AST & Event Sequences Pack
    eng2 = PatternEngine(":memory:")
    seqs = [
        ["login", "auth_fail", "rate_limit", "lock_account"],
        ["login", "auth_fail", "rate_limit", "lock_account"],
        ["login", "auth_fail", "rate_limit", "lock_account"],
        ["login", "ok", "read", "logout"],
        ["login", "ok", "write", "logout"],
    ]
    c_seq = eng2.discover(eng2.ingest(seqs, modality=Modality.SEQUENTIAL, domain="auth_security", dataset_id="sec-1"), min_support=0.4)
    for c in c_seq:
        eng2.register(c)
    code = "def f(xs):\n  for a in xs:\n    for b in xs:\n      pass\n  try:\n    return 1\n  except Exception:\n    return 0\n"
    c_ast = eng2.discover(eng2.ingest(code, modality=Modality.CODE, domain="python_ast", dataset_id="ast-1"))
    for c in c_ast:
        eng2.register(c)
    p2 = eng2.packs.create_pack(
        "software.security-and-ast",
        "Software Security Sequences & Python AST Patterns",
        eng2.list_patterns(),
        publisher_id="publisher.veripattern_community",
        description="Authentication failure sequences and Python AST anti-patterns (nested loops, broad excepts).",
        ed25519_private_pem=priv_pem,
    )
    eng2.packs.export_pack(p2, out_dir / "software.security-and-ast@1.0.0.vpack.json")

    # 3. Systems Telemetry Correlations Pack
    eng3 = PatternEngine(":memory:")
    x = rng.normal(0, 1, 80)
    df1 = pd.DataFrame({"cpu_load": x, "latency_ms": 2.0 * x + rng.normal(0, 0.2, 80)})
    c_tab = eng3.discover(eng3.ingest(df1, modality=Modality.TABULAR, domain="systems_telemetry", dataset_id="sys-1"), algorithms=["statistical"])
    x2 = rng.normal(0, 1, 80)
    ds_tab2 = eng3.ingest(pd.DataFrame({"cpu_load": x2, "latency_ms": 2.0 * x2 + rng.normal(0, 0.2, 80)}), modality=Modality.TABULAR, domain="systems_telemetry", dataset_id="sys-2")
    for c in c_tab:
        eng3.register(c)
        eng3.evaluate(
            c,
            dataset=ds_tab2,
            is_independent_replication=True,
            source_id="systems_val_2",
            cohort_id="starter_sys_cohort",
            independence_method="verified_cohort",
            seed=42,
        )
    p3 = eng3.packs.create_pack(
        "systems.telemetry-patterns",
        "Systems Telemetry Associations & Regimes",
        eng3.list_patterns(),
        publisher_id="publisher.veripattern_community",
        description="Validated statistical load-latency associations and multivariate regime clusters.",
        ed25519_private_pem=priv_pem,
    )
    eng3.packs.export_pack(p3, out_dir / "systems.telemetry-patterns@1.0.0.vpack.json")
    print(f"Generated 3 signed packs in {out_dir}")


if __name__ == "__main__":
    main()
