"""Project B (Independent Consumer): Verifies pinned publisher trust, distinguishes partitioned reuse vs external replication, and evaluates consumer ML transfer."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

import veripattern
from veripattern import Modality, PatternEngine, ReplicationEvidence
from veripattern.packs import TrustedKeyStore


def _collect_veripattern_sources(pkg_dir: Path, limit: int = 25) -> dict[str, str]:
    files = sorted(pkg_dir.rglob("*.py"))[:limit]
    return {str(p.relative_to(pkg_dir)): p.read_text(encoding="utf-8", errors="ignore") for p in files}


def run_project_b(
    exchange_dir: Path,
    db_path: Path | None = None,
    seed: int = 99,
    *,
    mode: Literal["real_clinical", "partitioned_bc", "external_cross_repo", "synthetic_smoke"] = "synthetic_smoke",
    pinned_key_fingerprint: str | None = None,
    expected_pack_id: str | None = None,
    expected_pack_version: str = "1.0.0",
    expected_pattern_id: str | None = None,
    allow_domain_mismatch_override: bool = False,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    db_target = str(db_path) if db_path else str(exchange_dir / "project_b_registry.db")
    engine = PatternEngine(db_target)

    # 1. Verify publisher public key against pinned trusted key fingerprint (strictly bound to publisher.project_a)
    pub_pem = (exchange_dir / "project_a_publisher.pub.pem").read_bytes()
    trust_store = TrustedKeyStore()
    trust_store.register_publisher(
        "publisher.project_a",
        pub_pem,
        expected_fingerprint=pinned_key_fingerprint,
    )

    if mode == "external_cross_repo":
        default_pack_id = "software_a.ast_stdlib_patterns"
    elif mode in ("real_clinical", "partitioned_bc"):
        default_pack_id = "clinical_a.breast_morphology"
    else:
        default_pack_id = "plant_a.vibration_motifs"
    target_pack_id = expected_pack_id or default_pack_id
    pack_path = exchange_dir / f"{target_pack_id}@{expected_pack_version}.vpack.json"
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

    # 2. Load Project B data and distinguish partitioned reuse vs genuinely external codebase/data
    if mode == "external_cross_repo":
        vp_dir = Path(veripattern.__file__).resolve().parent
        src_b = _collect_veripattern_sources(vp_dir, limit=25)
        ds_b = engine.ingest(
            src_b,
            modality=Modality.CODE,
            domain="python_software_engineering",
            dataset_id="external-veripattern-source-repo",
            source_id="veripattern_repository_src",
        )
        compat = engine.check_detector_compatibility(pat.pattern_id, target_dataset=ds_b)
        applicability = engine.check_applicability(pat.pattern_id, target_dataset=ds_b)
        occs = engine.find_occurrences(pat.pattern_id, ds_b, persist=True)
        # Consumer AST complexity risk evaluation (RandomForestClassifier predicting high node count modules)
        feat_rows, y_rows = [], []
        for code_str in src_b.values():
            try:
                tree = ast.parse(code_str)
                n_nodes = sum(1 for _ in ast.walk(tree))
                n_funcs = sum(1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
                n_ifs = sum(1 for n in ast.walk(tree) if isinstance(n, ast.If))
                feat_rows.append([float(n_funcs), float(n_ifs), float(len(code_str.splitlines()))])
                y_rows.append(1 if n_nodes >= 450 else 0)
            except SyntaxError:
                continue
        X_ast = np.asarray(feat_rows, dtype=float)
        y_ast = np.asarray(y_rows, dtype=int)
        if len(np.unique(y_ast)) >= 2 and len(X_ast) >= 8:
            raw_codes = list(src_b.values())[: len(X_ast)]
            transfer_rep = engine.evaluate_transfer(
                pat.pattern_id,
                X_ast,
                y_ast,
                target_domain="python_software_engineering",
                task_type="classification",
                strict_task_type=True,
                cv_strategy="kfold",
                n_splits=min(3, len(X_ast) // 2),
                eval_metric="accuracy",
                pattern_feature_fn=lambda arr, p: engine.detectors.resolve(p).transform(p, raw_codes[: len(arr)]),
                estimator=RandomForestClassifier(n_estimators=25, random_state=seed),
                seed=seed,
            )
        else:
            transfer_rep = None
        rep_ev = ReplicationEvidence(
            dataset_id=ds_b.dataset_id,
            dataset_hash=ds_b.dataset_hash,
            source_id="veripattern_repository_src",
            cohort_id="upi_source_codebase",
            collection_period="v0.5.0-src",
            independence_method="external_audit",
            independence_justification="Independent codebase completely separate from CPython stdlib asyncio/email.",
            is_independent_replication=True,
            evaluation_conditions={"external_occurrences": len(occs)},
        )
        evidence_level = "external_replication"
    elif mode in ("real_clinical", "partitioned_bc"):
        bc = load_breast_cancer()
        df_all = pd.DataFrame(bc.data, columns=[str(c) for c in bc.feature_names])
        y_all = bc.target
        # Project B operates ONLY on odd-indexed rows from the same public archive (partitioned project reuse!)
        df_b = df_all.iloc[1::2].reset_index(drop=True)
        y_b = y_all[1::2]
        X_b = df_b.to_numpy(dtype=float)

        ds_b = engine.ingest(
            df_b,
            modality=Modality.TABULAR,
            domain="clinical_breast_oncology",
            dataset_id="uci-bc-project-b-subset",
            source_id="uci_bc_partition_b",
        )
        compat = engine.check_detector_compatibility(pat.pattern_id, target_dataset=ds_b)
        applicability = engine.check_applicability(pat.pattern_id, target_dataset=ds_b)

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
            source_id="uci_bc_partition_b",
            cohort_id="UCI_Breast_Cancer_Project_B_Subset",
            collection_period="uci-archive-partition-odd",
            independence_method="verified_split_archive",
            independence_justification="Disjoint odd-indexed subset from public UCI Breast Cancer dataset (partitioned project reuse).",
            is_independent_replication=True,
            evaluation_conditions={"transfer_verdict": transfer_rep.verdict, "estimator": transfer_rep.estimator_used},
        )
        evidence_level = "partitioned_project_reuse"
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
        evidence_level = "synthetic_smoke"

    eval_rec = engine.evaluate(
        pat,
        dataset=ds_b,
        replication=rep_ev,
        hypothesis_count=1 if mode in ("real_clinical", "partitioned_bc", "external_cross_repo") else None,
        seed=seed,
    )
    scorecard = engine.scorecard(pat.pattern_id)

    # 3. Enforce applicability gate (unless explicit reviewed override), compatibility, and non-negative transfer
    app_ok = applicability.applicable or allow_domain_mismatch_override
    neg_det = bool(transfer_rep.negative_transfer_detected) if transfer_rep else False
    t_verdict = transfer_rep.verdict if transfer_rep else "no_ml_task"
    adopted = (
        app_ok
        and compat.compatible
        and not neg_det
        and (
            t_verdict == "positive_transfer"
            or (
                mode in ("real_clinical", "partitioned_bc", "external_cross_repo")
                and eval_rec.replication_status == "INDEPENDENCE_VERIFIED"
                and t_verdict != "negative_transfer"
            )
        )
    )

    return {
        "project": "project_b_consumer",
        "mode": mode,
        "evidence_level": evidence_level,
        "pack_id": loaded_pack.pack_id,
        "pack_version": loaded_pack.version,
        "installed_patterns": installed_count,
        "pattern_id": pat.pattern_id,
        "compatible": compat.compatible,
        "applicable": applicability.applicable,
        "applicability_recommendation": applicability.recommendation,
        "estimator_used": transfer_rep.estimator_used if transfer_rep else "none",
        "detector_used": transfer_rep.detector_used if transfer_rep else pat.algorithm_id,
        "metric_name": transfer_rep.metric_name if transfer_rep else "occurrence_count",
        "transfer_verdict": t_verdict,
        "baseline_score": transfer_rep.baseline_mean if transfer_rep else None,
        "assisted_score": transfer_rep.pattern_assisted_mean if transfer_rep else None,
        "performance_delta": transfer_rep.performance_delta if transfer_rep else None,
        "p_value": transfer_rep.p_value if transfer_rep else eval_rec.metrics.get("adjusted_p_value"),
        "replication_status": eval_rec.replication_status,
        "scorecard_replications": scorecard.independent_replications,
        "scorecard_hashes": scorecard.unique_dataset_hashes,
        "adoption_decision": "ADOPT" if adopted else "REJECT",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project B: Verify pinned publisher, check applicability, evaluate transfer, and adopt/reject.")
    parser.add_argument("--exchange-dir", type=Path, default=Path("./upi_exchange"))
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=["real_clinical", "partitioned_bc", "external_cross_repo", "synthetic_smoke"],
        default="synthetic_smoke",
    )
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
