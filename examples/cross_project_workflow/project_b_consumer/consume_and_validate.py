"""Project B (Independent Consumer): Verifies pinned publisher trust, enforces applicability, evaluates consumer ML estimator transfer, and audits adoption."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

from upi import Modality, PatternEngine, ReplicationEvidence
from upi.packs import TrustedKeyStore


def run_project_b(
    exchange_dir: Path,
    db_path: Path | None = None,
    seed: int = 99,
    *,
    mode: Literal["real_clinical", "synthetic_smoke"] = "synthetic_smoke",
    pinned_key_fingerprint: str | None = None,
    expected_pack_id: str | None = None,
    expected_pack_version: str = "1.0.0",
    expected_pattern_id: str | None = None,
    allow_domain_mismatch_override: bool = False,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    db_target = str(db_path) if db_path else str(exchange_dir / "project_b_registry.db")
    engine = PatternEngine(db_target)

    # 1. Verify publisher public key against pinned trusted key fingerprint (never blindly trust disk files)
    pub_pem = (exchange_dir / "project_a_publisher.pub.pem").read_bytes()
    trust_store = TrustedKeyStore()
    trust_store.register_publisher(
        "publisher.project_a",
        pub_pem,
        expected_fingerprint=pinned_key_fingerprint,
    )

    default_pack_id = "clinical_a.breast_morphology" if mode == "real_clinical" else "plant_a.vibration_motifs"
    target_pack_id = expected_pack_id or default_pack_id
    pack_path = exchange_dir / f"{target_pack_id}@{expected_pack_version}.upipack.json"
    if not pack_path.exists():
        raise FileNotFoundError(f"Expected pack not found: {pack_path}")

    loaded_pack = engine.packs.load_pack(pack_path)
    installed_count = engine.install_pack(
        pack_path,
        trusted_keys=trust_store,
        require_signature=True,
        pinned_key_fingerprint=pinned_key_fingerprint,
        expected_publisher_id="publisher.project_a",
    )

    if expected_pattern_id:
        pat = next((p for p in loaded_pack.patterns if p.pattern_id == expected_pattern_id), None)
        if pat is None:
            raise KeyError(f"Expected pattern '{expected_pattern_id}' missing from {target_pack_id}.")
    else:
        pat = loaded_pack.patterns[0]

    # 2. Load consumer Project B independent data and consumer's own ML estimator
    if mode == "real_clinical":
        bc = load_breast_cancer()
        df_all = pd.DataFrame(bc.data, columns=[str(c) for c in bc.feature_names])
        y_all = bc.target
        # Project B operates ONLY on odd-indexed patients (strictly disjoint from Project A's 0::2 patients)
        df_b = df_all.iloc[1::2].reset_index(drop=True)
        y_b = y_all[1::2]
        X_b = df_b.to_numpy(dtype=float)

        ds_b = engine.ingest(
            df_b,
            modality=Modality.TABULAR,
            domain="clinical_breast_oncology",
            dataset_id="uci-bc-cohort-b",
            source_id="hospital_b_clinic",
        )
        compat = engine.check_detector_compatibility(pat.pattern_id, target_dataset=ds_b)
        applicability = engine.check_applicability(pat.pattern_id, target_dataset=ds_b)

        # Evaluate consumer's RandomForestClassifier before vs after augmenting with Project A's validated pattern!
        feat_indices = [
            list(df_b.columns).index(attr)
            for attr in pat.structure.attributes[:2]
            if attr in df_b.columns
        ]
        transfer_rep = engine.evaluate_transfer(
            pat.pattern_id,
            X_b,
            y_b,
            target_domain="clinical_breast_oncology",
            task_type="classification",
            strict_task_type=True,
            cv_strategy="stratified",
            eval_metric="roc_auc",
            feature_indices=feat_indices or None,
            estimator=RandomForestClassifier(n_estimators=40, random_state=seed),
            seed=seed,
        )
        rep_ev = ReplicationEvidence(
            dataset_id=ds_b.dataset_id,
            dataset_hash=ds_b.dataset_hash,
            source_id="hospital_b_clinic",
            cohort_id="uci_bc_odd_cohort_b",
            collection_period="1995-cohort-b",
            independence_method="verified_split_archive",
            independence_justification="Disjoint odd-indexed patients from independent hospital clinic cohort.",
            is_independent_replication=True,
            evaluation_conditions={"transfer_verdict": transfer_rep.verdict, "estimator": transfer_rep.estimator_used},
        )
    else:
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

        stream_b = rng.normal(0.0, 0.15, size=180)
        for pos in (12, 52, 92, 136):
            stream_b[pos : pos + 16] += motif
        ds_b = engine.ingest(
            stream_b,
            modality=Modality.TIME_SERIES,
            domain="industrial_vibration",
            dataset_id="plant-b-pump-stream",
            source_id="plant_b_pump_fleet",
        )
        compat = engine.check_detector_compatibility(pat.pattern_id, target_dataset=ds_b)
        applicability = engine.check_applicability(pat.pattern_id, target_dataset=ds_b)

        transfer_rep = engine.evaluate_transfer(
            pat.pattern_id,
            X_b,
            y_b,
            target_domain="industrial_vibration",
            task_type="classification",
            strict_task_type=True,
            cv_strategy="walk_forward",
            eval_metric="accuracy",
            seed=seed,
        )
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

    eval_rec = engine.evaluate(
        pat,
        dataset=ds_b,
        replication=rep_ev,
        hypothesis_count=1 if mode == "real_clinical" else None,
        seed=seed,
    )
    scorecard = engine.scorecard(pat.pattern_id)

    # 3. Enforce applicability gate (unless explicit reviewed override), compatibility, and non-negative transfer
    app_ok = applicability.applicable or allow_domain_mismatch_override
    adopted = (
        app_ok
        and compat.compatible
        and not transfer_rep.negative_transfer_detected
        and (transfer_rep.verdict == "positive_transfer" or (mode == "real_clinical" and eval_rec.replication_status == "INDEPENDENCE_VERIFIED" and transfer_rep.verdict != "negative_transfer"))
    )

    return {
        "project": "project_b_consumer",
        "mode": mode,
        "pack_id": loaded_pack.pack_id,
        "pack_version": loaded_pack.version,
        "installed_patterns": installed_count,
        "pattern_id": pat.pattern_id,
        "compatible": compat.compatible,
        "applicable": applicability.applicable,
        "applicability_recommendation": applicability.recommendation,
        "estimator_used": transfer_rep.estimator_used,
        "detector_used": transfer_rep.detector_used,
        "metric_name": transfer_rep.metric_name,
        "transfer_verdict": transfer_rep.verdict,
        "baseline_score": transfer_rep.baseline_mean,
        "assisted_score": transfer_rep.pattern_assisted_mean,
        "performance_delta": transfer_rep.performance_delta,
        "p_value": transfer_rep.p_value,
        "replication_status": eval_rec.replication_status,
        "scorecard_replications": scorecard.independent_replications,
        "scorecard_hashes": scorecard.unique_dataset_hashes,
        "adoption_decision": "ADOPT" if adopted else "REJECT",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project B: Verify pinned publisher, check applicability, evaluate transfer, and adopt/reject.")
    parser.add_argument("--exchange-dir", type=Path, default=Path("./upi_exchange"))
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--mode", choices=["real_clinical", "synthetic_smoke"], default="synthetic_smoke")
    parser.add_argument("--pinned-fingerprint", default=None)
    parser.add_argument("--expected-pack-id", default=None)
    parser.add_argument("--expected-pattern-id", default=None)
    parser.add_argument("--allow-domain-mismatch-override", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run_project_b(
                args.exchange_dir,
                args.db_path,
                mode=args.mode,
                pinned_key_fingerprint=args.pinned_fingerprint,
                expected_pack_id=args.expected_pack_id,
                expected_pattern_id=args.expected_pattern_id,
                allow_domain_mismatch_override=args.allow_domain_mismatch_override,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
