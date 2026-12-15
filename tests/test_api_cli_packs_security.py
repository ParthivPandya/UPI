"""Tests for REST API, API-key RBAC, Pattern Packs, Differential Privacy, and 3-domain benchmarks."""

import hashlib

import pytest

from veripattern.benchmarks import run_all_benchmarks
from veripattern.core.models import PatternDefinition, PatternFamily
from veripattern.privacy import PrivacyBudget, laplace_count, laplace_rate
from veripattern.sdk.engine import PatternEngine


def test_rest_api_rbac_and_lifecycle():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from veripattern.api.app import create_app

    secret_key = "veripattern-secret-token"
    key_hash = hashlib.sha256(secret_key.encode("utf-8")).hexdigest()
    eng = PatternEngine(":memory:")
    fastapi_app = create_app(eng, api_keys={key_hash: "admin"})
    client = TestClient(fastapi_app)

    assert client.get("/health").status_code == 200
    assert client.get("/patterns").status_code == 401
    assert client.get("/patterns", headers={"X-API-Key": "wrong"}).status_code == 403

    headers = {"X-API-Key": secret_key}
    resp = client.post(
        "/discover",
        headers=headers,
        json={
            "data": {"a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "b": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]},
            "modality": "tabular",
            "domain": "test_api",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["discovered_count"] >= 1
    pid = body["patterns"][0]["pattern_id"]

    assert client.get(f"/patterns/{pid}/explain", headers=headers).status_code == 200
    assert client.get(f"/patterns/{pid}/jsonld", headers=headers).status_code == 200
    assert client.get(f"/patterns/{pid}/provo", headers=headers).status_code == 200


def test_signed_pattern_pack_tamper_detection(tmp_path):
    eng1 = PatternEngine(":memory:")
    pat = PatternDefinition(
        pattern_id="P-PACK-1",
        name="Pack Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="test",
    )
    eng1.register(pat)
    pack_file = tmp_path / "test.vpack.json"
    eng1.export_pack("pack.test", "Test Pack", pack_file, signing_secret="my-secret")

    eng2 = PatternEngine(":memory:")
    count = eng2.install_pack(pack_file, signing_secret="my-secret")
    assert count == 1
    assert eng2.get_pattern("P-PACK-1") is not None

    # Tamper with pack file
    tampered = pack_file.read_text(encoding="utf-8").replace("Pack Pattern", "Tampered Pattern")
    pack_file.write_text(tampered, encoding="utf-8")
    try:
        eng2.install_pack(pack_file, signing_secret="my-secret")
        assert False, "Tampered pack should have failed verification"
    except ValueError as exc:
        assert "mismatch" in str(exc).lower() or "verification failed" in str(exc).lower()


def test_differential_privacy_budget():
    budget = PrivacyBudget(total_epsilon=1.0)
    budget.consume(0.4)
    assert abs(budget.remaining - 0.6) < 1e-9
    c = laplace_count(100, epsilon=0.4, seed=42)
    r = laplace_rate(40, 100, epsilon=0.4, seed=42)
    assert c >= 0.0
    assert 0.0 <= r <= 1.0


def test_cli_and_three_domain_benchmarks():
    report = run_all_benchmarks(seed=42)
    assert len(report["domains"]) == 3
    assert report["domains"][0]["motif_found"] is True
    assert report["domains"][1]["sequential_discovered"] >= 1
    assert report["domains"][2]["tabular_discovered"] >= 1

    pytest.importorskip("typer")
    from typer.testing import CliRunner

    from veripattern.cli.main import app as cli_app

    runner = CliRunner()
    res = runner.invoke(cli_app, ["--help"])
    assert res.exit_code == 0
    assert "discover" in res.stdout
