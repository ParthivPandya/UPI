"""Project A (Independent Publisher): Discover, validate, and export Ed25519-signed patterns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from upi import Modality, PatternEngine, ReplicationEvidence
from upi.packs import generate_ed25519_keypair


def run_project_a(exchange_dir: Path, db_path: Path | None = None, seed: int = 42) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    exchange_dir.mkdir(parents=True, exist_ok=True)
    db_target = str(db_path) if db_path else str(exchange_dir / "project_a_registry.db")
    engine = PatternEngine(db_target)

    # Plant A Train Bench: recurring 16-sample bearing-spall vibration signature
    motif = np.sin(np.linspace(0, 2 * np.pi, 16)) * 2.5
    train_sig = rng.normal(0.0, 0.15, size=180)
    for pos in (20, 65, 110, 150):
        train_sig[pos : pos + 16] += motif

    ds_train = engine.ingest(
        train_sig,
        modality=Modality.TIME_SERIES,
        domain="industrial_vibration",
        dataset_id="plant-a-bench-train",
        source_id="plant_a_turbine_1",
    )
    cands = engine.discover(ds_train, algorithms=["temporal"], window_size=16)
    motif_cand = next(c for c in cands if c.pattern.pattern_type == "time_series_motif")
    engine.register(motif_cand)

    # Plant A Independent Holdout Cohort (separate turbine line)
    val_sig = rng.normal(0.0, 0.15, size=180)
    for pos in (16, 48, 96, 144):
        val_sig[pos : pos + 16] += motif
    ds_val = engine.ingest(
        val_sig,
        modality=Modality.TIME_SERIES,
        domain="industrial_vibration",
        dataset_id="plant-a-bench-val",
        source_id="plant_a_turbine_2",
    )
    rep_ev = ReplicationEvidence(
        dataset_id=ds_val.dataset_id,
        dataset_hash=ds_val.dataset_hash,
        source_id="plant_a_turbine_2",
        cohort_id="plant_a_holdout_cohort",
        collection_period="2026-Q4",
        independence_method="verified_cohort",
        independence_justification="Separate physical test bench and telemetry acquisition run.",
        is_independent_replication=True,
    )
    eval_rec = engine.evaluate(motif_cand, dataset=ds_val, replication=rep_ev, seed=seed)
    scorecard = engine.scorecard(motif_cand.pattern.pattern_id)

    # Sign & publish JSON-only Pattern Pack + trusted publisher public key
    priv_pem, pub_pem = generate_ed25519_keypair()
    key_path = exchange_dir / "project_a_publisher.pub.pem"
    key_path.write_bytes(pub_pem)

    pack = engine.packs.create_pack(
        "plant_a.vibration_motifs",
        "Plant A Validated Bearing Spall Motifs",
        [engine.get_pattern(motif_cand.pattern.pattern_id)],  # type: ignore[list-item]
        version="1.0.0",
        author="Plant A Engineering",
        description="Independently replicated 16-sample industrial bearing motif.",
        ed25519_private_pem=priv_pem,
    )
    pack_path = engine.packs.publish_to_directory(pack, exchange_dir, ed25519_public_pem=pub_pem)

    summary = {
        "project": "project_a_publisher",
        "pattern_id": motif_cand.pattern.pattern_id,
        "verification_state": scorecard.verification_state,
        "replication_status": eval_rec.replication_status,
        "pack_path": str(pack_path),
        "public_key_path": str(key_path),
        "signing_key_id": pack.signing_key_id,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Project A: Discover, validate, and publish signed UPI Pattern Pack.")
    parser.add_argument("--exchange-dir", type=Path, default=Path("./upi_exchange"))
    parser.add_argument("--db-path", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(run_project_a(args.exchange_dir, args.db_path), indent=2))


if __name__ == "__main__":
    main()
