"""Tests for the GitHub launch kit: signed starter packs, MCP server, and dataset adapters."""

from pathlib import Path

from veripattern.mcp import create_mcp_server
from veripattern.sdk import PatternEngine


def test_starter_packs_verify_with_community_public_key():
    packs_dir = Path(__file__).resolve().parent.parent / "packs"
    pub_pem = (packs_dir / "veripattern_community_public.pem").read_bytes()
    pack_files = sorted(packs_dir.glob("*.vpack.json"))
    assert len(pack_files) == 3

    eng = PatternEngine(":memory:")
    total_installed = 0
    for pf in pack_files:
        pack = eng.packs.load_pack(pf)
        ok, msg = eng.packs.verify_pack(pack, ed25519_public_pem=pub_pem)
        assert ok is True, f"{pf.name} failed verification: {msg}"
        total_installed += eng.packs.install_pack(
            pack, eng.storage, ed25519_public_pem=pub_pem, require_signature=True
        )
    assert total_installed >= 10


def test_mcp_server_initialization():
    import importlib.util

    if importlib.util.find_spec("fastmcp") is not None:
        mcp = create_mcp_server(":memory:")
        assert mcp.name == "VeriPattern (formerly UPI)"
    else:
        try:
            create_mcp_server(":memory:")
            raise AssertionError("Expected ImportError when fastmcp is absent")
        except ImportError as exc:
            assert "fastmcp" in str(exc)
