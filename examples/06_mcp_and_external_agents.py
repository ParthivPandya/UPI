"""Example 6: Exposing Validated UPI Knowledge to External AI Agents via MCP."""

from __future__ import annotations

from veripattern import Modality, PatternEngine
from veripattern.mcp import create_mcp_server


def main() -> None:
    eng = PatternEngine(":memory:")
    ds = eng.ingest(
        [["login", "mfa_fail", "lockout"], ["login", "mfa_fail", "lockout"], ["login", "ok", "dashboard"]],
        modality=Modality.SEQUENTIAL,
        domain="security",
    )
    for c in eng.discover(ds, min_support=0.5):
        eng.register(c)

    mcp = create_mcp_server(":memory:")
    print("MCP Server initialized:", mcp.name)
    print("Registered patterns ready for external agent queries:", len(eng.list_patterns()))


if __name__ == "__main__":
    main()
