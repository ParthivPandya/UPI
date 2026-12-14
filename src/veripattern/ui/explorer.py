"""Standalone HTML Pattern Explorer generator (zero external frontend dependencies)."""

from __future__ import annotations

import html
from pathlib import Path

from veripattern.sdk.engine import PatternEngine


def generate_explorer_html(engine: PatternEngine, output_path: str | Path = "upi_explorer.html") -> Path:
    """Render all registered patterns, verification states, DNA dimensions, and relationships to a static HTML file."""
    patterns = engine.list_patterns(include_archived=True, limit=500)
    rows = []
    for p in patterns:
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(p.pattern_id)}</code></td>"
            f"<td>{html.escape(p.name)}</td>"
            f"<td>{html.escape(p.context.domain)}</td>"
            f"<td>{html.escape(p.context.modality.value)}</td>"
            f"<td><span class='badge {html.escape(p.lifecycle.verification_state.value)}'>"
            f"{html.escape(p.lifecycle.verification_state.value)}</span></td>"
            f"<td>{html.escape(p.algorithm_id)}</td>"
            f"<td>{html.escape(p.structure.abstract_structure[:80])}</td>"
            "</tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>VeriPattern Pattern Explorer</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }}
  h1 {{ color: #38bdf8; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; background: #1e293b; }}
  th, td {{ padding: 0.65rem 0.8rem; border-bottom: 1px solid #334155; text-align: left; font-size: 0.9rem; }}
  th {{ background: #020617; color: #94a3b8; }}
  .badge {{ padding: 0.2rem 0.5rem; border-radius: 9999px; font-size: 0.75rem; font-weight: 600; }}
  .verified {{ background: #166534; color: #dcfce7; }}
  .unverified {{ background: #475569; color: #f1f5f9; }}
  .preliminary {{ background: #854d0e; color: #fef9c3; }}
  .contested {{ background: #991b1b; color: #fee2e2; }}
</style>
</head>
<body>
  <h1>VeriPattern (formerly UPI) — Registry Explorer</h1>
  <p>Total Patterns: <strong>{len(patterns)}</strong></p>
  <table>
    <thead>
      <tr><th>Pattern ID</th><th>Name</th><th>Domain</th><th>Modality</th><th>State</th><th>Algorithm</th><th>Structure</th></tr>
    </thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table>
</body>
</html>
"""
    out = Path(output_path)
    out.write_text(doc, encoding="utf-8")
    return out
