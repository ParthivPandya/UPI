"""End-to-end verification of the two-project workflow (Project A -> UPI Signed Pack -> Project B)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_project_a_to_project_b_isolated_subprocesses(tmp_path):
    exchange_dir = tmp_path / "shared_exchange"
    db_a = tmp_path / "project_a.db"
    db_b = tmp_path / "project_b.db"

    script_a = ROOT / "examples" / "cross_project_workflow" / "project_a_publisher" / "publish_patterns.py"
    script_b = ROOT / "examples" / "cross_project_workflow" / "project_b_consumer" / "consume_and_validate.py"

    res_a = subprocess.run(
        [sys.executable, str(script_a), "--exchange-dir", str(exchange_dir), "--db-path", str(db_a)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    out_a = json.loads(res_a.stdout)
    assert out_a["verification_state"] == "verified"
    assert out_a["replication_status"] == "verified_independent"
    pack_path = Path(out_a["pack_path"])
    assert pack_path.exists()

    # Project B runs independently in its own subprocess and SQLite DB
    res_b = subprocess.run(
        [sys.executable, str(script_b), "--exchange-dir", str(exchange_dir), "--db-path", str(db_b)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    out_b = json.loads(res_b.stdout)
    assert out_b["installed_patterns"] == 1
    assert out_b["compatible"] is True
    assert out_b["transfer_verdict"] == "positive_transfer"
    assert out_b["replication_status"] == "verified_independent"
    assert out_b["adoption_decision"] == "ADOPT"
    assert out_b["scorecard_replications"] >= 1

    # Tampering the exchanged pack must cause Project B to reject installation
    tampered_data = json.loads(pack_path.read_text(encoding="utf-8"))
    tampered_data["author"] = "Untrusted Actor"
    pack_path.write_text(json.dumps(tampered_data), encoding="utf-8")

    res_bad = subprocess.run(
        [sys.executable, str(script_b), "--exchange-dir", str(exchange_dir), "--db-path", str(tmp_path / "b_bad.db")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode != 0
