"""Project A (Independent Publisher): Discover, validate, and export Ed25519-signed patterns (supports both real clinical Breast Cancer cohort and synthetic TS smoke test)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from upi import Modality, PatternEngine, ReplicationEvidence
from upi.packs import generate_ed25519_keypair


def run_project_a(
    exchange_dir: Path,
    db_path: Path | None = None,
    seed: int = 42,
    mode: Literal["real_clinical", "synthetic_smoke"] = "synthetic_smoke",
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    exchange_dir.mkdir(parents=True, exist_ok=True)
    db_target = str(db_path) if db_path else str(exchange_dir / "project_a_registry.db")
    engine = PatternEngine(db_target)

    if mode == "real_clinical":
        bc = load_breast_cancer()
        mean_cols = [str(c) for c in bc.feature_names if str(c).startswith("mean ")]
        df_all = pd.DataFrame(bc.data, columns=[str(c) for c in bc.feature_names])[mean_cols]
        # Cohort A gets strictly even-indexed rows split into Cohort A train (0::4) and Cohort A val (2::4)
        df_train = df_all.iloc[0::4].reset_index(drop=True)
        df_val = df_all.iloc[2::4].reset_index(drop=True)

        ds_train = engine.ingest(
            df_train,
            modality=Modality.TABULAR,
            domain="clinical_breast_oncology",
            dataset_id="uci-bc-cohort-a-train",
            source_id="hospital_a_registry",
        )
        cands = engine.discover(ds_train, algorithms=["statistical"], corr_threshold=0.7, p_threshold=0.01)
        bivar_cands = [c for c in cands if c.pattern.pattern_type == "bivariate_association"]
        for c in bivar_cands:
            engine.register(c)

        ds_val = engine.ingest(
            df_val,
            modality=Modality.TABULAR,
            domain="clinical_breast_oncology",
            dataset_id="uci-bc-cohort-a-val",
            source_id="hospital_a_holdout",
        )
        rep_ev = ReplicationEvidence(
            dataset_id=ds_val.dataset_id,
            dataset_hash=ds_val.dataset_hash,
            source_id="hospital_a_holdout",
            cohort_id="uci_bc_even_holdout",
            collection_period="1995-cohort",
            independence_method="verified_split_archive",
            independence_justification="Disjoint patient subset (2::4 vs 0::4) from archived UCI Breast Cancer benchmark.",
            is_independent_replication=True,
        )
        batch_recs = engine.evaluate_batch(bivar_cands, dataset=ds_val, replication=rep_ev, n_permutations=500, seed=seed)
        verified_idx = next(
            i for i, c in enumerate(bivar_cands) if c.pattern.lifecycle.verification_state.value == "verified"
        )
        target_cand = bivar_cands[verified_idx]
        eval_rec = batch_recs[verified_idx]
        pack_id = "clinical_a.breast_morphology"
        pack_name = "Hospital A Breast Morphology Associations (UCI Public Split)"
        desc = "Verified statistical morphology association discovered on disjoint Cohort A patients."
    else:
        # Synthetic industrial bearing-spall vibration smoke test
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
        target_cand = next(c for c in cands if c.pattern.pattern_type == "time_series_motif")
        engine.register(target_cand)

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
        eval_rec = engine.evaluate(target_cand, dataset=ds_val, replication=rep_ev, seed=seed)
        pack_id = "plant_a.vibration_motifs"
        pack_name = "Plant A Validated Bearing Spall Motifs"
        desc = "Synthetic smoke test: independently replicated 16-sample industrial bearing motif."

    scorecard = engine.scorecard(target_cand.pattern.pattern_id)

    priv_pem, pub_pem = generate_ed25519_keypair()
    key_path = exchange_dir / "project_a_publisher.pub.pem"
    key_path.write_bytes(pub_pem)

    published_pat = engine.get_pattern(target_cand.pattern.pattern_id)
    assert published_pat is not None
    pack = engine.packs.create_pack(
        pack_id,
        pack_name,
        [published_pat],
        version="1.0.0",
        author="Project A Engineering",
        publisher_id="publisher.project_a",
        description=desc,
        ed25519_private_pem=priv_pem,
    )
    pack_path = engine.packs.publish_to_directory(pack, exchange_dir, ed25519_public_pem=pub_pem)

    return {
        "project": "project_a_publisher",
        "mode": mode,
        "pack_id": pack.pack_id,
        "pack_version": pack.version,
        "publisher_id": pack.publisher_id,
        "pattern_id": target_cand.pattern.pattern_id,
        "verification_state": scorecard.verification_state,
        "replication_status": eval_rec.replication_status,
        "pack_path": str(pack_path),
        "public_key_path": str(key_path),
        "signing_key_id": pack.signing_key_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project A: Discover, validate, and publish signed UPI Pattern Pack.")
    parser.add_argument("--exchange-dir", type=Path, default=Path("./upi_exchange"))
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--mode", choices=["real_clinical", "synthetic_smoke"], default="synthetic_smoke")
    args = parser.parse_args()
    print(json.dumps(run_project_a(args.exchange_dir, args.db_path, mode=args.mode), indent=2))


if __name__ == "__main__":
    main()
