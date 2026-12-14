"""FastMCP server exposing UPI pattern discovery, search, validation, and explanation tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from veripattern.core.models import Modality
from veripattern.sdk.engine import PatternEngine


def create_mcp_server(db_path: str | Path = "veripattern_registry.db") -> Any:
    """Create a FastMCP server wrapping a PatternEngine instance."""
    try:
        from fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError(
            "UPI MCP server requires 'fastmcp'. Install with `pip install fastmcp`."
        ) from exc

    engine = PatternEngine(storage=db_path)
    mcp = FastMCP("VeriPattern (formerly UPI)")

    @mcp.tool()
    def upi_search_patterns(query: str, top_k: int = 10) -> list[dict[str, Any]]:
        """Search registered UPI patterns by query or pattern ID."""
        matches = engine.search(query, top_k=top_k)
        return [
            {
                "pattern_id": m.pattern.pattern_id,
                "name": m.pattern.name,
                "domain": m.pattern.context.domain,
                "modality": m.pattern.context.modality.value,
                "verification_state": m.pattern.lifecycle.verification_state.value,
                "score": m.score,
                "classification": m.classification,
                "applicable": m.applicable,
                "warnings": m.warnings,
            }
            for m in matches
        ]

    @mcp.tool()
    def upi_explain_pattern(pattern_id: str) -> dict[str, Any]:
        """Return structured human- and machine-readable explanation and limitations for a pattern."""
        return engine.explain(pattern_id).model_dump(mode="json")

    @mcp.tool()
    def upi_discover_tabular(rows: list[dict[str, Any]], domain: str = "general", register: bool = True) -> dict[str, Any]:
        """Ingest tabular rows, discover statistical patterns, and optionally register candidates."""
        ds = engine.ingest(rows, modality=Modality.TABULAR, domain=domain)
        cands = engine.discover(ds)
        if register:
            for c in cands:
                engine.register(c)
        return {
            "dataset_id": ds.dataset_id,
            "discovered_count": len(cands),
            "patterns": [
                {
                    "pattern_id": c.pattern.pattern_id,
                    "name": c.pattern.name,
                    "verification_state": c.pattern.lifecycle.verification_state.value,
                }
                for c in cands
            ],
        }

    @mcp.tool()
    def upi_analyze_contradiction(pattern_a_id: str, pattern_b_id: str) -> dict[str, Any]:
        """Compare two patterns to determine whether they contradict or apply to different conditions."""
        return engine.analyze_contradiction(pattern_a_id, pattern_b_id).model_dump(mode="json")

    return mcp
