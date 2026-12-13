"""Project B (Independent Consumer): Verify signed pack, check applicability/compatibility, run walk-forward transfer evaluation, and audit adoption."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from upi import Modality, PatternEngine, ReplicationEvidence
from upi.packs import TrustedKeyStore


def run_project_b(exchange_dir: Path, db_path: Path | None = None, seed: int = 99) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    db_target = str(db_path) if db_path else str(exchange_dir / "project_b_registry.db")
    engine = PatternEngine(db_target)

    # 1. Load trusted publisher public key & install ONLY cryptographically verified pack
    pub_pem = (exchange_dir / "project_a_publisher.pub.pem").read_bytes()
    trust_store = TrustedKeyStore()
    trust_store.register_key(pub_pem)

    pack_files = sorted(exchange_dir.glob("*.upipack.json"))
    if not pack_files:
        raise FileNotFoundError(f"No .upipack.json packs found in {exchange_dir}")
    installed_count = engine.install_pack(pack_files[0], trusted_keys=trust_store, require_signature=True)
    pat = engine.list_patterns()[0]

    # 2. Construct Project B's independent pump telemetry dataset (motif vs energy-matched distractor at random offsets)
    motif = np.sin(np.linspace(0, 2 * np.pi, 16)) * 2.5
    distractor = np.cos(np.linspace(0, 5 * np.pi, 16)) * 2.5
    X_list, y_list = [], []
    for i in range(140):
        win = rng.normal(0.0, 0.4, size=48)
        off = int(rng.integers(0, 32))
        if i % 2 == 0:
            win[off : off + 16] += motif * 1.5
            y_list.append(1)
        else:
            win[off : off + 16] += distractor * 1.5
            y_list.append(0)
        X_list.append(win)
    X_b = np.asarray(X_list)
    y_b = np.asarray(y_list)

    # Also evaluate raw time-series stream from Plant B for independent replication evidence
    stream_b = rng.normal(0.0, 0.15, size=180)
    for pos in (12, 52, 92, 136):
        stream_b[pos : pos + 16] += motif
    ds_b = engine.ingest(
        stream_b,
        modality=Modality.TIME_SERIES,
        domain="industrial_pump_plant_b",
        dataset_id="plant-b-pump-stream",
        source_id="plant_b_pump_fleet",
    )

    # 3. Check Detector Compatibility & Applicability BEFORE model training
    compat = engine.check_detector_compatibility(pat.pattern_id, target_dataset=ds_b)
    applicability = engine.check_applicability(pat.pattern_id, target_dataset=ds_b)

    # 4. Run fold-isolated walk-forward transferability experiment on Project B labeled windows
    transfer_rep = engine.evaluate_transfer(
        pat.pattern_id,
        X_b,
        y_b,
        target_domain="industrial_pump_plant_b",
        task_type="classification",
        cv_strategy="walk_forward",
        eval_metric="accuracy",
        seed=seed,
    )

    # 5. Record Project B's independent replication evidence cleanly
    rep_ev = ReplicationEvidence(
        dataset_id=ds_b.dataset_id,
        dataset_hash=ds_b.dataset_hash,
        source_id="plant_b_pump_fleet",
        cohort_id="plant_b_production_pumps",
        collection_period="2026-Q4",
        independence_method="external_audit",
        independence_justification="Independent Project B registry, organization, and sensor hardware.",
        is_independent_replication=True,
        evaluation_conditions={"transfer_verdict": transfer_rep.verdict, "cv_strategy": transfer_rep.cv_strategy},
    )
    eval_rec = engine.evaluate(pat, dataset=ds_b, replication=rep_ev, seed=seed)
    scorecard = engine.scorecard(pat.pattern.pattern_id if hasattr(pat, "pattern") else pat.pattern_id)

    adopted = compat.compatible and not transfer_rep.negative_transfer_detected and transfer_rep.verdict == "positive_transfer"
    return {
        "project": "project_b_consumer",
        "installed_patterns": installed_count,
        "pattern_id": pat.pattern_id,
        "compatible": compat.compatible,
        "applicability_recommendation": applicability.recommendation,
        "transfer_verdict": transfer_rep.verdict,
        "baseline_acc": transfer_rep.baseline_mean,
        "assisted_acc": transfer_rep.pattern_assisted_mean,
        "performance_delta": transfer_rep.performance_delta,
        "p_value": transfer_rep.p_value,
        "replication_status": eval_rec.replication_status,
        "scorecard_replications": scorecard.independent_replications,
        "scorecard_hashes": scorecard.unique_dataset_hashes,
        "adoption_decision": "ADOPT" if adopted else "REJECT",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project B: Verify, check applicability, evaluate transfer, and adopt/reject pattern.")
    parser.add_argument("--exchange-dir", type=Path, default=Path("./upi_exchange"))
    parser.add_argument("--db-path", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(run_project_b(args.exchange_dir, args.db_path), indent=2))


if __name__ == "__main__":
    main()
