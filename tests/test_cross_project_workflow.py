"""End-to-end verification of two-project workflows (synthetic TS smoke test + real clinical Breast Cancer RandomForest reuse + pinned publisher trust)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from veripattern.packs import generate_ed25519_keypair

ROOT = Path(__file__).resolve().parent.parent


def test_project_a_to_project_b_synthetic_and_real_clinical_subprocesses(tmp_path):
    script_a = ROOT / "examples" / "cross_project_workflow" / "project_a_publisher" / "publish_patterns.py"
    script_b = ROOT / "examples" / "cross_project_workflow" / "project_b_consumer" / "consume_and_validate.py"

    # 1. Synthetic vibration smoke test with pinned publisher key fingerprint
    ex_syn = tmp_path / "ex_syn"
    res_a = subprocess.run(
        [sys.executable, str(script_a), "--exchange-dir", str(ex_syn), "--db-path", str(tmp_path / "a_syn.db"), "--mode", "synthetic_smoke"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    out_a = json.loads(res_a.stdout)
    assert out_a["verification_state"] == "verified"
    assert out_a["replication_status"] == "INDEPENDENCE_VERIFIED"
    pinned_fp = out_a["signing_key_id"]
    pack_path = Path(out_a["pack_path"])

    res_b = subprocess.run(
        [
            sys.executable,
            str(script_b),
            "--exchange-dir",
            str(ex_syn),
            "--db-path",
            str(tmp_path / "b_syn.db"),
            "--mode",
            "synthetic_smoke",
            "--pinned-fingerprint",
            pinned_fp,
            "--expected-pack-id",
            out_a["pack_id"],
            "--expected-pattern-id",
            out_a["pattern_id"],
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    out_b = json.loads(res_b.stdout)
    assert out_b["installed_patterns"] == 1
    assert out_b["compatible"] is True
    assert out_b["applicable"] is True
    assert out_b["transfer_verdict"] == "positive_transfer"
    assert out_b["replication_status"] == "INDEPENDENCE_VERIFIED"
    assert out_b["adoption_decision"] == "ADOPT"
    assert out_b["scorecard_replications"] >= 1

    # 2. Security check: Attacker replaces BOTH pack and public key in directory -> pinned key rejects it!
    _, attacker_pub = generate_ed25519_keypair()
    Path(out_a["public_key_path"]).write_bytes(attacker_pub)
    res_swap = subprocess.run(
        [
            sys.executable,
            str(script_b),
            "--exchange-dir",
            str(ex_syn),
            "--db-path",
            str(tmp_path / "b_swap.db"),
            "--pinned-fingerprint",
            pinned_fp,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_swap.returncode != 0

    # Tampered pack JSON also fails verification
    tampered = json.loads(pack_path.read_text(encoding="utf-8"))
    tampered["author"] = "Mallory"
    pack_path.write_text(json.dumps(tampered), encoding="utf-8")
    res_bad = subprocess.run(
        [sys.executable, str(script_b), "--exchange-dir", str(ex_syn), "--db-path", str(tmp_path / "b_bad.db")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode != 0

    # 3. Real Public Clinical Cohort Workflow (UCI Breast Cancer Cohort A -> Cohort B + consumer RandomForestClassifier)
    ex_real = tmp_path / "ex_real"
    ra = subprocess.run(
        [sys.executable, str(script_a), "--exchange-dir", str(ex_real), "--db-path", str(tmp_path / "a_real.db"), "--mode", "real_clinical"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    oa = json.loads(ra.stdout)
    assert oa["verification_state"] == "verified"

    rb = subprocess.run(
        [
            sys.executable,
            str(script_b),
            "--exchange-dir",
            str(ex_real),
            "--db-path",
            str(tmp_path / "b_real.db"),
            "--mode",
            "real_clinical",
            "--pinned-fingerprint",
            oa["signing_key_id"],
            "--expected-pack-id",
            oa["pack_id"],
            "--expected-pattern-id",
            oa["pattern_id"],
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    ob = json.loads(rb.stdout)
    assert ob["estimator_used"] == "RandomForestClassifier"
    assert ob["applicable"] is True
    assert ob["compatible"] is True
    assert ob["evidence_level"] == "partitioned_project_reuse"
    assert ob["replication_status"] == "INDEPENDENCE_VERIFIED"
    assert ob["adoption_decision"] == "ADOPT"

    # 4. Genuine External Multi-Repo AST Workflow (cpython stdlib asyncio -> stdlib email -> upi src/)
    ex_ext = tmp_path / "ex_ext"
    ra_ext = subprocess.run(
        [sys.executable, str(script_a), "--exchange-dir", str(ex_ext), "--db-path", str(tmp_path / "a_ext.db"), "--mode", "external_cross_repo"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    oa_ext = json.loads(ra_ext.stdout)
    assert oa_ext["evidence_level"] == "external_replication"
    assert oa_ext["verification_state"] == "verified"

    rb_ext = subprocess.run(
        [
            sys.executable,
            str(script_b),
            "--exchange-dir",
            str(ex_ext),
            "--db-path",
            str(tmp_path / "b_ext.db"),
            "--mode",
            "external_cross_repo",
            "--pinned-fingerprint",
            oa_ext["signing_key_id"],
            "--expected-pack-id",
            oa_ext["pack_id"],
            "--expected-pattern-id",
            oa_ext["pattern_id"],
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    ob_ext = json.loads(rb_ext.stdout)
    assert ob_ext["evidence_level"] == "external_replication"
    assert ob_ext["compatible"] is True
    assert ob_ext["replication_status"] == "INDEPENDENCE_VERIFIED"
    assert ob_ext["adoption_decision"] == "ADOPT"
