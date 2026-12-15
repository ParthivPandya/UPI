"""UPI Command-Line Interface: search, discover, install, inspect, validate, compare, export, benchmark, serve."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from veripattern.analyze import analyze as run_analysis
from veripattern.benchmarks.suite import run_all_benchmarks
from veripattern.sdk.engine import PatternEngine

app = typer.Typer(
    name="veripattern",
    help="VeriPattern (formerly UPI) CLI — discover, validate, compare, and reuse machine-discovered patterns.",
    no_args_is_help=True,
)
console = Console()


def _get_engine(db: str) -> PatternEngine:
    return PatternEngine(storage=db)


@app.command()
def analyze(
    source: Path = typer.Argument(..., help="Input CSV, JSON, Parquet, or NPY dataset"),
    target: str | None = typer.Option(None, help="Target column name for supervised validation/transfer"),
    task: str = typer.Option("auto", help="auto | classification | regression"),
    timestamp: str | None = typer.Option(None, help="Timestamp column name for chronological CV"),
    groups: str | None = typer.Option(None, help="Entity/group column name"),
    validation: str = typer.Option("auto", help="auto | stratified | kfold | group | walk_forward | purged_walk_forward | sliding_walk_forward"),
    horizon: int | None = typer.Option(None, help="Forecast horizon rows for temporal prediction"),
    domain: str = typer.Option("general", help="Domain name"),
    metric: str = typer.Option("auto", help="Evaluation metric (auto, accuracy, f1, roc_auc, pr_auc, brier, r2, mae, rmse)"),
    registry_db: str | None = typer.Option(None, help="Optional ExperimentRegistry SQLite DB path"),
    html_out: Path | None = typer.Option(None, "--html", help="Write self-contained HTML report"),
    json_out: Path | None = typer.Option(None, "--json", help="Write structured JSON report"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Run one-call 10-point leakage audit, pattern discovery, and leakage-free transferability check."""
    rep = run_analysis(
        source,
        target=target,
        task=task,  # type: ignore[arg-type]
        timestamp=timestamp,
        groups=groups,
        validation=validation,  # type: ignore[arg-type]
        forecast_horizon=horizon,
        domain=domain,
        metric=metric,
        registry_db=registry_db,
        output_html=html_out,
        output_json=json_out,
        seed=seed,
    )
    console.print(f"[cyan]{rep.summary}[/cyan]")
    for rec in rep.recommendations:
        console.print(f"  * {rec}")
    if html_out:
        console.print(f"[green]HTML report written to {html_out}[/green]")
    if json_out:
        console.print(f"[green]JSON report written to {json_out}[/green]")


@app.command()
def discover(
    source: Path = typer.Argument(..., help="Input dataset file (.csv, .json, .txt, .py, .npy)"),
    modality: str = typer.Option("tabular", help="Modality (tabular, time_series, sequential, graph, text, code)"),
    domain: str = typer.Option("general", help="Domain name"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Ingest a dataset, discover patterns, and register candidates."""
    eng = _get_engine(db)
    ds = eng.ingest(source, modality=modality, domain=domain)
    cands = eng.discover(ds)
    for c in cands:
        eng.register(c)
    console.print(f"[green]Discovered and registered {len(cands)} pattern(s)[/green] from {source} (dataset_id={ds.dataset_id}).")
    for c in cands:
        console.print(f"  - {c.pattern.pattern_id}: {c.pattern.name} [{c.pattern.lifecycle.verification_state.value}]")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query or pattern ID"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
    top_k: int = typer.Option(10, help="Max results"),
) -> None:
    """Search registered patterns."""
    eng = _get_engine(db)
    matches = eng.search(query, top_k=top_k)
    if not matches:
        console.print("[yellow]No matching patterns found.[/yellow]")
        return
    table = Table(title=f"VeriPattern Search Results for '{query}'")
    table.add_column("Pattern ID")
    table.add_column("Name")
    table.add_column("Domain")
    table.add_column("State")
    table.add_column("Score")
    for m in matches:
        table.add_row(
            m.pattern.pattern_id,
            m.pattern.name,
            m.pattern.context.domain,
            m.pattern.lifecycle.verification_state.value,
            f"{m.score:.3f}",
        )
    console.print(table)


@app.command()
def inspect(
    pattern_id: str = typer.Argument(..., help="Pattern ID to inspect"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Inspect a pattern definition and its explanation."""
    eng = _get_engine(db)
    pat = eng.get_pattern(pattern_id)
    if not pat:
        console.print(f"[red]Pattern not found:[/red] {pattern_id}")
        raise typer.Exit(code=1)
    expl = eng.explain(pattern_id)
    console.print_json(json.dumps({"pattern": pat.model_dump(mode="json"), "explanation": expl.model_dump(mode="json")}))


@app.command()
def validate(
    pattern_id: str = typer.Argument(..., help="Pattern ID to validate"),
    dataset: Path | None = typer.Option(None, help="Optional replication dataset file (.csv, .json, .npy)"),
    modality: str = typer.Option("tabular", help="Modality when --dataset is passed"),
    domain: str = typer.Option("general", help="Target domain when --dataset is passed"),
    independent: bool = typer.Option(False, help="Explicitly declare independent replication"),
    overlap: float = typer.Option(0.0, help="Declared shared sample overlap ratio [0.0..1.0]"),
    source_id: str = typer.Option("", help="Replication dataset source ID"),
    cohort_id: str = typer.Option("", help="Replication cohort ID"),
    correction: str = typer.Option("benjamini_hochberg", help="benjamini_hochberg | bonferroni"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Run statistical, replication, and evidence gate validation on a registered pattern."""
    eng = _get_engine(db)
    pat = eng.get_pattern(pattern_id)
    if not pat:
        console.print(f"[red]Pattern not found:[/red] {pattern_id}")
        raise typer.Exit(code=1)
    ds = eng.ingest(dataset, modality=modality, domain=domain, source_id=source_id) if dataset else None
    rec = eng.evaluate(
        pat,
        dataset=ds,
        is_independent_replication=True if independent else None,
        shared_sample_overlap_ratio=overlap,
        source_id=source_id,
        cohort_id=cohort_id,
        correction_method=correction,
    )
    console.print_json(rec.model_dump_json())


@app.command()
def applicability(
    pattern_id: str = typer.Argument(..., help="Pattern ID to check"),
    domain: str = typer.Option("general", help="Target domain"),
    modality: str = typer.Option("tabular", help="Target modality"),
    features: str = typer.Option("", help="Comma-separated available feature names"),
    samples: int = typer.Option(50, help="Available target sample count"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Check target-domain applicability and detector compatibility without evaluating similarity blindly."""
    eng = _get_engine(db)
    feat_list = [f.strip() for f in features.split(",") if f.strip()] if features else None
    try:
        app_rep = eng.check_applicability(
            pattern_id, domain=domain, modality=modality, features=feat_list, sample_count=samples
        )
        comp_rep = eng.check_detector_compatibility(
            pattern_id, target_modality=modality, available_features=feat_list
        )
    except KeyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print_json(json.dumps({"applicability": app_rep.model_dump(mode="json"), "compatibility": comp_rep.model_dump(mode="json")}))


@app.command()
def compare(
    pattern_a: str = typer.Argument(..., help="First pattern ID"),
    pattern_b: str = typer.Argument(..., help="Second pattern ID"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Compare two patterns via Pattern DNA and Contradiction analysis."""
    eng = _get_engine(db)
    pa = eng.get_pattern(pattern_a)
    pb = eng.get_pattern(pattern_b)
    if not pa or not pb:
        console.print("[red]Both pattern IDs must exist in registry.[/red]")
        raise typer.Exit(code=1)
    dna_cmp = eng.compare_dna(pa, pb)
    contra = eng.analyze_contradiction(pattern_a, pattern_b, persist=False)
    console.print_json(json.dumps({"dna_comparison": dna_cmp.model_dump(mode="json"), "contradiction": contra.model_dump(mode="json")}))


@app.command()
def export(
    pattern_id: str = typer.Argument(..., help="Pattern ID to export"),
    format: str = typer.Option("json", help="Export format: json | jsonld | provo"),
    output: Path | None = typer.Option(None, help="Output file path"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Export a pattern in UPI JSON, JSON-LD, or W3C PROV-O format."""
    eng = _get_engine(db)
    pat = eng.get_pattern(pattern_id)
    if not pat:
        console.print(f"[red]Pattern not found:[/red] {pattern_id}")
        raise typer.Exit(code=1)
    if format == "jsonld":
        data = eng.export_json_ld(pattern_id)
    elif format == "provo":
        data = eng.export_prov_o(pattern_id)
    else:
        data = pat.model_dump(mode="json")
    text = json.dumps(data, indent=2, default=str)
    if output:
        output.write_text(text, encoding="utf-8")
        console.print(f"[green]Exported to {output}[/green]")
    else:
        console.print(text)


@app.command()
def install(
    pack_path: Path = typer.Argument(..., help="Path to .vpack.json file"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
    secret: str | None = typer.Option(None, help="Optional HMAC signing secret"),
    public_key: Path | None = typer.Option(None, help="Ed25519 public key PEM path"),
    allow_unsigned_local: bool = typer.Option(False, help="Allow unsigned packs for local development only"),
) -> None:
    """Verify and install a Pattern Pack into the local registry."""
    eng = _get_engine(db)
    pub_bytes = public_key.read_bytes() if public_key else None
    count = eng.install_pack(
        pack_path,
        signing_secret=secret,
        ed25519_public_pem=pub_bytes,
        allow_unsigned_local=allow_unsigned_local,
    )
    console.print(f"[green]Installed {count} pattern(s) from {pack_path}.[/green]")


@app.command()
def publish(
    pack_id: str = typer.Argument(..., help="Pack ID to create and publish"),
    name: str = typer.Option(..., help="Pack display name"),
    registry_dir: Path = typer.Option(Path("./upi_packs"), help="Target registry directory"),
    private_key: Path | None = typer.Option(None, help="Ed25519 private key PEM path for signing"),
    allow_unsigned_local: bool = typer.Option(False, help="Allow unsigned packs for local development only"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Bundle local patterns into a signed/hashed Pattern Pack and publish to a registry directory."""
    eng = _get_engine(db)
    pats = eng.list_patterns(limit=500)
    priv_bytes = private_key.read_bytes() if private_key else None
    pack = eng.packs.create_pack(pack_id, name, pats, ed25519_private_pem=priv_bytes)
    pub_bytes = None
    if priv_bytes is not None:
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_pem_private_key

        pub_bytes = (
            load_pem_private_key(priv_bytes, password=None)
            .public_key()
            .public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        )
    dest = eng.packs.publish_to_directory(
        pack,
        registry_dir,
        ed25519_public_pem=pub_bytes,
        allow_unsigned_local=allow_unsigned_local,
    )
    console.print(f"[green]Published {len(pats)} pattern(s) to {dest}[/green]")


@app.command()
def uninstall(
    pack_id: str = typer.Argument(..., help="Pack ID to uninstall (archives its patterns)"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Uninstall a Pattern Pack by archiving its patterns without destroying provenance."""
    eng = _get_engine(db)
    cnt = eng.packs.uninstall_pack(pack_id, eng.storage)
    console.print(f"[yellow]Archived {cnt} pattern(s) from pack '{pack_id}'.[/yellow]")


@app.command()
def update(
    pack_id: str = typer.Argument(..., help="Pack ID to update from registry directory"),
    registry_dir: Path = typer.Option(Path("./packs"), help="Registry directory"),
    public_key: Path | None = typer.Option(None, help="Ed25519 public key PEM path"),
    allow_unsigned_local: bool = typer.Option(False, help="Allow unsigned packs for local development only"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Update an installed Pattern Pack to the latest version available in a registry directory."""
    eng = _get_engine(db)
    pub_bytes = public_key.read_bytes() if public_key else None
    updated, msg = eng.packs.update_pack(
        pack_id,
        registry_dir,
        eng.storage,
        ed25519_public_pem=pub_bytes,
        allow_unsigned_local=allow_unsigned_local,
    )
    color = "green" if updated else "yellow"
    console.print(f"[{color}]{msg}[/{color}]")


@app.command()
def ui(
    output: Path = typer.Option(Path("upi_explorer.html"), help="Output HTML file path"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Generate a standalone HTML Pattern Explorer view of the registry."""
    from veripattern.ui.explorer import generate_explorer_html

    eng = _get_engine(db)
    path = generate_explorer_html(eng, output)
    console.print(f"[green]Generated VeriPattern Pattern Explorer at {path}[/green]")


@app.command()
def benchmark(
    output: Path | None = typer.Option(None, help="Optional JSON file to write reproducible benchmark results"),
) -> None:
    """Run the reproducible 3-domain UPI benchmark suite."""
    report = run_all_benchmarks(seed=42)
    text = json.dumps(report, indent=2, default=str)
    if output:
        output.write_text(text, encoding="utf-8")
        console.print(f"[green]Benchmark results written to {output}[/green]")
    else:
        console.print_json(text)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Start the VeriPattern REST API server."""
    try:
        import uvicorn

        from veripattern.api.app import create_app
    except ImportError as exc:
        typer.secho(
            f"VeriPattern REST API requires optional dependencies (missing '{exc.name}'). "
            'Install with `pip install "veripattern[api]"`.',
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    eng = _get_engine(db)
    fastapi_app = create_app(
        eng,
        allow_unauthenticated_local=host in ("127.0.0.1", "localhost", "::1"),
    )
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command()
def mcp(
    db: str = typer.Option("veripattern_registry.db", help="SQLite registry path"),
) -> None:
    """Start the VeriPattern Model Context Protocol (MCP) server over stdio for AI agents."""
    try:
        from veripattern.mcp.server import create_mcp_server
    except ImportError as exc:
        typer.secho(
            f"VeriPattern MCP server requires optional dependencies (missing '{exc.name}'). "
            'Install with `pip install "veripattern[mcp]"`.',
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    server = create_mcp_server(db_path=db)
    server.run()


def legacy_upi_app() -> None:
    """Deprecated CLI alias redirecting `upi` invocations to `veripattern`."""
    typer.echo(
        "DeprecationWarning: The `upi` CLI command has been renamed to `veripattern`. "
        "Please switch to `veripattern` (legacy alias will be removed in v1.0.0).",
        err=True,
    )
    app()


if __name__ == "__main__":
    app()
