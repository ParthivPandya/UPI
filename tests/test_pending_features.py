"""Tests for all newly completed UPI features: Ed25519 packs, tenant API, async SDK, media/spatial/FFT/shapelets, calibration, federated DP, and adapters."""

import asyncio
import hashlib

import numpy as np
import pandas as pd
import pytest

from veripattern.adapters import UPIPatternFeatureTransformer, log_pattern_to_mlflow, to_pytorch_tensor
from veripattern.core.models import Modality, PatternDefinition, PatternFamily, VisibilityTier
from veripattern.packs.manager import generate_ed25519_keypair
from veripattern.privacy import FederatedPatternCoordinator, PrivacyBudget
from veripattern.sdk import AsyncPatternEngine, PatternEngine
from veripattern.storage.s3_adapter import S3ObjectStorageAdapter


def test_image_video_spatial_and_fft_shapelet_discovery():
    rng = np.random.default_rng(11)
    eng = PatternEngine(":memory:")

    # Image
    img = rng.normal(0.5, 0.2, size=(16, 16, 3))
    c_img = eng.discover(eng.ingest(img, modality=Modality.IMAGE, domain="vision"))
    assert any(c.pattern.pattern_type == "visual_spatial_structure" for c in c_img)

    # Video
    vid = np.zeros((10, 8, 8))
    vid[3:6] = 1.0
    c_vid = eng.discover(eng.ingest(vid, modality=Modality.VIDEO, domain="surveillance"))
    assert any(c.pattern.pattern_type == "video_motion_transition" for c in c_vid)

    # Spatial
    pts = np.vstack([rng.normal(0, 0.1, (10, 2)), rng.normal(5, 0.1, (10, 2))])
    c_spa = eng.discover(eng.ingest(pts, modality=Modality.SPATIAL, domain="geo"))
    assert any(c.pattern.pattern_type == "spatial_hotspot" for c in c_spa)

    # Temporal FFT periodic + shapelet
    t = np.linspace(0, 8 * np.pi, 128)
    periodic = np.sin(t) + rng.normal(0, 0.05, 128)
    c_ts = eng.discover(eng.ingest(periodic, modality=Modality.TIME_SERIES, domain="acoustics"), window_size=16)
    ts_types = {c.pattern.pattern_type for c in c_ts}
    assert "periodic_pattern" in ts_types
    assert "shapelet_candidate" in ts_types


def test_validation_calibration_and_sensitivity():
    rng = np.random.default_rng(5)
    eng = PatternEngine(":memory:")
    x = rng.normal(0, 1, 80)
    df1 = pd.DataFrame({"x": x, "y": 2.0 * x + rng.normal(0, 0.2, 80)})
    cands = eng.discover(eng.ingest(df1, modality=Modality.TABULAR, domain="cal", dataset_id="cal-1"), algorithms=["statistical"])
    assoc = next(c for c in cands if c.pattern.pattern_type == "bivariate_association")
    eng.register(assoc)

    x2 = rng.normal(0, 1, 80)
    ds2 = eng.ingest(pd.DataFrame({"x": x2, "y": 2.0 * x2 + rng.normal(0, 0.2, 80)}), modality=Modality.TABULAR, domain="cal", dataset_id="cal-2")
    rec = eng.evaluate(assoc, dataset=ds2, seed=5)
    assert rec.confidence_dimensions.calibration is not None
    assert rec.confidence_dimensions.temporal_stability is not None
    assert rec.confidence_dimensions.calibration > 0.7


def test_ed25519_packs_dependencies_publish_uninstall(tmp_path):
    priv, pub = generate_ed25519_keypair()
    eng = PatternEngine(":memory:")
    p = PatternDefinition(
        pattern_id="P-ED-1",
        name="Ed25519 Pattern",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="test",
    )
    pack = eng.packs.create_pack("pack.ed", "Ed Pack", [p], ed25519_private_pem=priv)
    ok, _ = eng.packs.verify_pack(pack, ed25519_public_pem=pub)
    assert ok is True

    # Publish & search directory
    reg_dir = tmp_path / "registry"
    eng.packs.publish_to_directory(pack, reg_dir, ed25519_public_pem=pub)
    found = eng.packs.search_directory(reg_dir, "ed")
    assert len(found) == 1

    # Install & uninstall
    cnt = eng.packs.install_pack(pack, eng.storage, ed25519_public_pem=pub, require_signature=True)
    assert cnt == 1
    archived = eng.packs.uninstall_pack("pack.ed", eng.storage)
    assert archived == 1
    assert eng.get_pattern("P-ED-1").lifecycle.deprecated is True


def test_federated_dp_aggregation():
    coord = FederatedPatternCoordinator()
    pat = PatternDefinition(name="Fed Pattern", pattern_family=PatternFamily.STATISTICAL, pattern_type="fed")
    b1 = PrivacyBudget(total_epsilon=2.0)
    b2 = PrivacyBudget(total_epsilon=2.0)
    c1 = coord.prepare_node_contribution("org-a", pat, sample_count=200, positive_count=150, epsilon=1.0, budget=b1, seed=1)
    c2 = coord.prepare_node_contribution("org-b", pat, sample_count=300, positive_count=210, epsilon=1.0, budget=b2, seed=2)
    agg = coord.aggregate([c1, c2])
    assert agg.participating_nodes == 2
    assert 0.0 <= agg.estimated_support_rate <= 1.0


def test_tenant_isolation_in_rest_api():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from veripattern.api.app import create_app

    k_a = "key-tenant-a"
    k_b = "key-tenant-b"
    h_a = hashlib.sha256(k_a.encode()).hexdigest()
    h_b = hashlib.sha256(k_b.encode()).hexdigest()

    eng = PatternEngine(":memory:")
    app = create_app(
        eng,
        api_keys={
            h_a: {"role": "contributor", "tenant_id": "tenant-a"},
            h_b: {"role": "reader", "tenant_id": "tenant-b"},
        },
    )
    client = TestClient(app)

    priv_pat = PatternDefinition(
        pattern_id="PRIV-A",
        name="Tenant A Secret",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="secret",
        visibility=VisibilityTier.PRIVATE,
    )
    res = client.post("/patterns", headers={"X-API-Key": k_a}, json=priv_pat.model_dump(mode="json"))
    assert res.status_code == 201

    # Tenant A sees it; Tenant B does NOT
    assert client.get("/patterns/PRIV-A", headers={"X-API-Key": k_a}).status_code == 200
    assert client.get("/patterns/PRIV-A", headers={"X-API-Key": k_b}).status_code == 404


def test_async_sdk_and_ml_s3_adapters():
    async def _run():
        aeng = AsyncPatternEngine(":memory:")
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], "b": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]})
        ds = await aeng.ingest(df, modality=Modality.TABULAR, domain="async_test")
        cands = await aeng.discover(ds)
        assert len(cands) >= 1
        await aeng.register(cands[0])
        return cands[0].pattern

    pat = asyncio.run(_run())
    tr = UPIPatternFeatureTransformer([pat]).fit(np.ones((5, 3)))
    X_out = tr.transform(np.ones((5, 3)))
    assert X_out.shape == (5, 4)
    assert len(tr.get_feature_names_out()) == 4

    import importlib.util

    if importlib.util.find_spec("torch") is not None:
        tensor = to_pytorch_tensor([pat])
        assert tensor.shape[0] == 1
    else:
        try:
            to_pytorch_tensor([pat])
            raise AssertionError("Expected ImportError when torch is absent")
        except ImportError as exc:
            assert "torch" in str(exc) or "ml" in str(exc)

    mlf = log_pattern_to_mlflow(pat)
    assert mlf["params"]["pattern_id"] == pat.pattern_id

    # Mock S3 client
    store = {}

    class _MockS3:
        def put_object(self, Bucket, Key, Body, ContentType):
            store[(Bucket, Key)] = Body

        def get_object(self, Bucket, Key):
            class _Body:
                def __init__(self, b):
                    self._b = b

                def read(self):
                    return self._b

            return {"Body": _Body(store[(Bucket, Key)])}

    s3 = S3ObjectStorageAdapter("veripattern-bucket", client=_MockS3())
    eng = PatternEngine(":memory:")
    pack = eng.packs.create_pack("s3.pack", "S3 Pack", [pat])
    s3.put_pack(pack)
    loaded = s3.get_pack("s3.pack", "1.0.0")
    assert loaded.pack_id == "s3.pack"
