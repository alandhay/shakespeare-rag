"""Command line interface.

Thin by design: every command resolves config, calls into a service, and renders
the result. No retrieval, ingestion or scoring logic lives in this module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from scriptrag.chunk import Chunker
from scriptrag.config import PROJECT_ROOT, Config, SourceConfig, get_config
from scriptrag.eval import (
    EvalHarness,
    EvalRun,
    GoldenSetError,
    QueryType,
    SelectionError,
    append_golden,
    build_query,
    counts_by_type,
    load_golden,
    metric_names,
    parse_selection,
    validate,
    write_run,
)
from scriptrag.eval.importer import Resolution, read_candidates, resolve, summarise
from scriptrag.index import (
    ChunkStore,
    EmbeddingError,
    IndexNotBuiltError,
    IndexService,
    IndexStaleError,
    VectorStoreError,
)
from scriptrag.index.service import IndexResult
from scriptrag.ingest import DocumentCache, IngestService, SourceError, export_works
from scriptrag.logging import configure_logging
from scriptrag.models import Chunk, ChunkReport, IngestReport
from scriptrag.retrieve import (
    FilterError,
    RerankError,
    Result,
    Retriever,
    UnknownRetrieverError,
    available_retrievers,
    build_retrievers,
    reciprocal_rank_fusion,
)

golden_app = typer.Typer(
    name="golden",
    help="Build and check the hand-written golden set.",
    no_args_is_help=True,
)

app = typer.Typer(
    name="scriptrag",
    help="Retrieval over a corpus of theatrical scripts.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
app.add_typer(golden_app, name="golden")


def _bootstrap() -> Config:
    config = get_config()
    configure_logging(config.logging)
    return config


@app.command("config")
def show_config() -> None:
    """Print the fully resolved configuration as JSON."""
    config = _bootstrap()
    console.print_json(config.model_dump_json(indent=2))


@app.command()
def ingest(
    limit: Annotated[
        int | None, typer.Option("--limit", "-n", help="Ingest at most N objects.")
    ] = None,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Re-fetch from the source, ignoring cache hits.")
    ] = False,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Disable the cache entirely for this run.")
    ] = False,
    show: Annotated[int, typer.Option("--show", help="List the first N ingested documents.")] = 20,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the report as JSON instead of tables.")
    ] = False,
) -> None:
    """Fetch the corpus from the configured source into the local cache."""
    config = _bootstrap()
    if refresh:
        config.cache.force_refresh = True
    if no_cache:
        config.cache.enabled = False

    try:
        report = IngestService.from_config(config).run(limit=limit)
    except SourceError as exc:
        console.print(f"[bold red]Source error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    if as_json:
        console.print_json(json.dumps(_report_as_dict(report), indent=2))
    else:
        _render_report(report, config, show=show)

    # A run that listed objects but produced no documents is a failure, not a
    # quiet success -- exit non-zero so a pipeline notices.
    if report.listed > 0 and report.ingested == 0:
        raise typer.Exit(code=1)


@app.command()
def chunk(
    samples: Annotated[
        int, typer.Option("--samples", "-s", help="Show N sample chunks in full.")
    ] = 10,
    play: Annotated[
        str | None, typer.Option("--play", help="Only chunk works whose title contains this.")
    ] = None,
    per_work: Annotated[
        bool, typer.Option("--per-work", help="Show the full per-work statistics table.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit chunks as JSON instead of tables.")
    ] = False,
) -> None:
    """Parse the corpus into chunks and report parse coverage."""
    config = _bootstrap()
    try:
        documents = IngestService.from_config(config).run().documents
    except SourceError as exc:
        console.print(f"[bold red]Source error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    if play:
        needle = play.casefold()
        documents = [d for d in documents if needle in d.title.casefold()]
        if not documents:
            console.print(f"[bold red]No work matches[/] {play!r}")
            raise typer.Exit(code=1)

    report = Chunker(config.chunking).run(documents)

    if as_json:
        console.print_json(json.dumps([_chunk_as_dict(c) for c in report.chunks], indent=2))
    else:
        _render_chunk_report(report, config, per_work=per_work, samples=samples)

    # Any play that failed to parse is a defect, not a warning to scroll past.
    if report.failed:
        raise typer.Exit(code=1)


@app.command()
def index(
    force: Annotated[
        bool, typer.Option("--force", "-f", help="Rebuild even if the corpus is unchanged.")
    ] = False,
    dense: Annotated[
        bool,
        typer.Option("--dense", help="Also embed chunks via Bedrock. This costs money."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="With --dense, report what would be sent and stop."),
    ] = False,
) -> None:
    """Chunk the corpus and build the retrieval indexes.

    BM25 is built by default. Embedding is opt-in behind ``--dense`` because it
    is the only step that costs money, and ``--dry-run`` reports what would be
    sent without sending it.
    """
    config = _bootstrap()
    try:
        result = IndexService(config).build(force=force, dense=dense, dry_run=dry_run)
    except SourceError as exc:
        console.print(f"[bold red]Source error:[/] {exc}")
        raise typer.Exit(code=2) from exc
    except EmbeddingError as exc:
        console.print(f"[bold red]Embedding error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    _render_index_result(result, config)

    if result.chunk_report.failed:
        raise typer.Exit(code=1)


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="What to search for.")],
    k: Annotated[int | None, typer.Option("-k", help="How many results to return.")] = None,
    play: Annotated[
        str | None, typer.Option("--play", help='Narrow to a play, e.g. "Hamlet".')
    ] = None,
    character: Annotated[
        list[str] | None,
        typer.Option("--character", "-c", help="Require a character present. Repeatable."),
    ] = None,
    speaker: Annotated[
        str | None, typer.Option("--speaker", help="Require a single-speech chunk by them.")
    ] = None,
    act: Annotated[str | None, typer.Option("--act", help='e.g. "IV" or "ACT IV".')] = None,
    scene: Annotated[str | None, typer.Option("--scene", help='e.g. "I" or "SCENE I".')] = None,
    work_kind: Annotated[str | None, typer.Option("--work-kind", help='"play" or "poem".')] = None,
    using: Annotated[
        str, typer.Option("--using", "-u", help="Retrieval configuration to use.")
    ] = "bm25",
    full: Annotated[
        bool, typer.Option("--full", help="Print each chunk in full, not an extract.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit results as JSON.")] = False,
) -> None:
    """Search the corpus with one retrieval configuration."""
    config = _bootstrap()
    filters: dict[str, object] = {
        "play": play,
        "act": act,
        "scene": scene,
        "speaker": speaker,
        "work_kind": work_kind,
        "characters_present": list(character or ()),
    }
    filters = {key: value for key, value in filters.items() if value}

    try:
        retriever = build_retrievers(config, [using])[using]
        results = retriever.search(query, k=k or config.retrieval.default_k, filters=filters)
    except (IndexNotBuiltError, IndexStaleError, VectorStoreError) as exc:
        console.print(f"[bold red]Index error:[/] {exc}")
        raise typer.Exit(code=2) from exc
    except UnknownRetrieverError as exc:
        console.print(f"[bold red]Configuration error:[/] {exc}")
        raise typer.Exit(code=2) from exc
    except (EmbeddingError, RerankError) as exc:
        console.print(f"[bold red]Bedrock error:[/] {exc}")
        raise typer.Exit(code=2) from exc
    except FilterError as exc:
        console.print(f"[bold red]Filter error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    if as_json:
        console.print_json(json.dumps([_result_as_dict(r) for r in results], indent=2))
    else:
        _render_results(query, retriever.name, results, full=full)

    # No hits is a legitimate answer, not an error: say so and exit clean.
    if not results and not as_json:
        console.print("[yellow]No matching chunks.[/]")


@app.command("export-works")
def export_works_command(
    input_dir: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Directory holding the container file(s) to split.",
        ),
    ] = PROJECT_ROOT / "Source",
    out_dir: Annotated[
        Path, typer.Option("--out", "-o", help="Where to write one file per work.")
    ] = PROJECT_ROOT / "Source" / "works",
    show: Annotated[int, typer.Option("--show", help="List the first N files written.")] = 50,
) -> None:
    """Split container file(s) into one text file per work, plus a manifest.

    Reads ``--input`` non-recursively, so re-running this after the output
    directory already exists under it cannot pick its own output back up.
    """
    config = _bootstrap()
    # A dedicated source config: this command must read the containers
    # regardless of where the ambient corpus setting points, which after a first
    # export is the output directory.
    export_config = config.model_copy(
        update={
            "source": SourceConfig(
                kind="local",
                local_dir=input_dir,
                suffixes=config.source.suffixes,
                recursive=False,
            )
        }
    )

    try:
        report = IngestService.from_config(export_config).run()
    except SourceError as exc:
        console.print(f"[bold red]Source error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    if not report.documents:
        console.print(f"[bold red]Nothing to export:[/] no works found in {input_dir}")
        raise typer.Exit(code=1)

    result = export_works(report.documents, out_dir, ingest_config=export_config.ingest)

    summary = Table(title="Export summary", show_header=False, title_justify="left")
    summary.add_column("metric", style="bold")
    summary.add_column("value")
    summary.add_row("input", str(input_dir))
    summary.add_row("output", str(result.out_dir))
    summary.add_row("files written", str(result.count))
    summary.add_row("manifest", result.manifest_path.name)
    console.print(summary)

    if result.orphaned:
        console.print(
            f"[yellow]{len(result.orphaned)} pre-existing file(s) were not "
            "regenerated by this run and were left in place:[/]"
        )
        for path in result.orphaned:
            console.print(f"  {path.name}")

    if show > 0:
        files = Table(title=f"Files (first {min(show, result.count)})", title_justify="left")
        files.add_column("filename", overflow="fold")
        files.add_column("kind")
        files.add_column("chars", justify="right")
        for path, doc in zip(result.written[:show], report.documents[:show], strict=False):
            files.add_row(path.name, doc.work_kind, f"{doc.char_count:,}")
        console.print(files)


@app.command("cache-clear")
def cache_clear() -> None:
    """Delete every entry from the local document cache."""
    config = _bootstrap()
    removed = DocumentCache(config.cache.dir, enabled=True).clear()
    console.print(f"Removed [bold]{removed}[/] cached object(s) from {config.cache.dir}")


def _report_as_dict(report: IngestReport) -> dict[str, object]:
    return {
        "listed": report.listed,
        "files_ingested": report.files_ingested,
        "containers_split": report.containers_split,
        "works_ingested": report.ingested,
        "skipped": len(report.skipped),
        "cache_hits": report.cache_hits,
        "fetched": report.fetched,
        "file_coverage": round(report.coverage, 4),
        "work_coverage": round(report.work_coverage, 4),
        "by_kind": report.counts_by_kind(),
        "missing_works": [{"key": k, "title": t} for k, t in report.missing_works],
        "documents": [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "work_kind": doc.work_kind,
                "key": doc.key,
                "chars": doc.char_count,
                "encoding": doc.encoding,
                "from_cache": doc.from_cache,
                "boilerplate_stripped": doc.boilerplate_stripped,
                "char_start": doc.char_start,
                "char_end": doc.char_end,
                "text_sha256": doc.text_sha256,
            }
            for doc in report.documents
        ],
        "skips": [
            {"key": s.key, "reason": s.reason.value, "detail": s.detail} for s in report.skipped
        ],
    }


def _render_report(report: IngestReport, config: Config, *, show: int) -> None:
    summary = Table(title="Ingestion summary", show_header=False, title_justify="left")
    summary.add_column("metric", style="bold")
    summary.add_column("value")
    kinds = report.counts_by_kind()
    summary.add_row("source", f"{config.source.kind}")
    summary.add_row("files listed", str(report.listed))
    summary.add_row("files ingested", str(report.files_ingested))
    summary.add_row("containers split", str(report.containers_split))
    summary.add_row("works ingested", str(report.ingested))
    summary.add_row("  by kind", ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())) or "-")
    summary.add_row("skipped", str(len(report.skipped)))
    summary.add_row("cache hits / fetched", f"{report.cache_hits} / {report.fetched}")
    summary.add_row("file coverage", f"{report.coverage:.1%}")
    summary.add_row("work coverage", f"{report.work_coverage:.1%}")
    console.print(summary)

    if report.missing_works:
        missing = Table(
            title="Works in the table of contents but not in the body",
            title_justify="left",
        )
        missing.add_column("source key", overflow="fold")
        missing.add_column("title", style="red", overflow="fold")
        for key, title in report.missing_works:
            missing.add_row(key, title)
        console.print(missing)

    if report.skipped:
        skips = Table(title="Skipped", title_justify="left")
        skips.add_column("key")
        skips.add_column("reason", style="yellow")
        skips.add_column("detail", overflow="fold")
        for skip in report.skipped:
            skips.add_row(skip.key, skip.reason.value, skip.detail)
        console.print(skips)

    if report.documents and show > 0:
        shown = min(show, report.ingested)
        docs = Table(title=f"Works (first {shown} of {report.ingested})", title_justify="left")
        docs.add_column("#", justify="right")
        docs.add_column("doc_id", overflow="fold")
        docs.add_column("title", overflow="fold")
        docs.add_column("kind")
        docs.add_column("chars", justify="right")
        for doc in report.documents[:show]:
            docs.add_row(
                str(doc.ordinal),
                doc.doc_id,
                doc.title,
                doc.work_kind,
                f"{doc.char_count:,}",
            )
        console.print(docs)


if __name__ == "__main__":  # pragma: no cover
    app()


def _chunk_as_dict(chunk: Chunk) -> dict[str, object]:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "play": chunk.play,
        "work_kind": chunk.work_kind,
        "kind": chunk.kind,
        "act": chunk.act,
        "scene": chunk.scene,
        "location": chunk.location,
        "characters_present": list(chunk.characters_present),
        "speaker": chunk.speaker,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "part_index": chunk.part_index,
        "part_count": chunk.part_count,
        "token_estimate": chunk.token_estimate,
        "text": chunk.text,
    }


def _render_chunk_report(
    report: ChunkReport, config: Config, *, per_work: bool, samples: int
) -> None:
    tokens = [c.token_estimate for c in report.chunks] or [0]
    summary = Table(title="Parse statistics", show_header=False, title_justify="left")
    summary.add_column("metric", style="bold")
    summary.add_column("value")
    summary.add_row("works parsed", f"{len(report.parsed)} / {len(report.works)}")
    summary.add_row("parse coverage", f"{report.parse_coverage():.1%}")
    summary.add_row("chunks", f"{report.n_chunks:,}")
    summary.add_row(
        "  by kind",
        ", ".join(f"{k}={v}" for k, v in sorted(report.by_kind().items())) or "-",
    )
    summary.add_row(
        "acts / scenes",
        f"{sum(w.n_acts for w in report.parsed):,} / {sum(w.n_scenes for w in report.parsed):,}",
    )
    summary.add_row("speeches", f"{sum(w.n_speeches for w in report.parsed):,}")
    summary.add_row("distinct speakers", f"{sum(w.n_speakers for w in report.parsed):,}")
    summary.add_row("scenes split", f"{sum(w.n_split_scenes for w in report.parsed):,}")
    summary.add_row("oversized speeches", f"{sum(w.n_oversized for w in report.parsed):,}")
    summary.add_row(
        f"tokens (budget {config.chunking.max_tokens})",
        f"mean {sum(tokens) / len(tokens):.0f}, min {min(tokens)}, max {max(tokens)}",
    )
    if report.parsed:
        worst = min(report.parsed, key=lambda w: w.coverage)
        summary.add_row(
            "text coverage",
            f"lowest {worst.coverage:.1%} ({worst.title[:40]}) -- remainder is front matter",
        )
    console.print(summary)

    if report.failed:
        failures = Table(title="Works that FAILED to parse", title_justify="left")
        failures.add_column("title", overflow="fold")
        failures.add_column("kind")
        failures.add_column("reason", style="red", overflow="fold")
        for work in report.failed:
            failures.add_row(work.title, work.work_kind, work.failure or "-")
        console.print(failures)

    if per_work:
        table = Table(title="Per work", title_justify="left")
        table.add_column("title", overflow="fold")
        table.add_column("kind")
        for header in ("acts", "scenes", "speeches", "speakers", "chunks", "split"):
            table.add_column(header, justify="right")
        table.add_column("cov", justify="right")
        for work in report.works:
            table.add_row(
                work.title,
                work.work_kind,
                str(work.n_acts),
                str(work.n_scenes),
                f"{work.n_speeches:,}",
                str(work.n_speakers),
                str(work.n_chunks),
                str(work.n_split_scenes),
                f"{work.coverage:.0%}",
            )
        console.print(table)

    if samples > 0 and report.chunks:
        _render_samples(report, samples)


def _render_samples(report: ChunkReport, samples: int) -> None:
    """Show chunks spread across the corpus rather than the first N in order.

    The first N would all come from one play's opening act, which tells you
    nothing about how the parser handles the rest.
    """
    step = max(1, len(report.chunks) // samples)
    chosen = report.chunks[::step][:samples]

    console.print(
        f"\n[bold]{len(chosen)} sample chunks[/] (every {step:,}th of "
        f"{report.n_chunks:,}, spread across the corpus)\n"
    )
    for chunk in chosen:
        header = " | ".join(
            part
            for part in (
                chunk.chunk_id,
                chunk.play,
                chunk.act,
                chunk.scene,
                chunk.location,
            )
            if part
        )
        console.print(f"[bold cyan]{header}[/]")
        meta = (
            f"  kind={chunk.kind}  part={chunk.part_index + 1}/{chunk.part_count}  "
            f"tokens~{chunk.token_estimate}  chars={chunk.char_start}-{chunk.char_end}"
        )
        if chunk.speaker:
            meta += f"  speaker={chunk.speaker}"
        console.print(f"[dim]{meta}[/]")
        if chunk.characters_present:
            console.print(f"[dim]  present: {', '.join(chunk.characters_present)}[/]")
        body = chunk.text if len(chunk.text) <= 700 else chunk.text[:700] + "\n[...]"
        console.print(body)
        console.print("[dim]" + "-" * 78 + "[/]\n")


def _render_index_result(result: IndexResult, config: Config) -> None:
    table = Table(title="Index", show_header=False, title_justify="left")
    table.add_column("metric", style="bold")
    table.add_column("value")
    table.add_row("directory", str(config.index.dir))
    table.add_row("fingerprint", result.fingerprint)
    table.add_row("chunks", f"{result.n_chunks:,}")
    table.add_row("action", "rebuilt" if result.rebuilt else "skipped")
    if result.skipped_reason:
        table.add_row("reason", result.skipped_reason)
    if result.meta:
        table.add_row("indexes", ", ".join(result.meta.indexes))
        table.add_row("built at", result.meta.built_at)
    console.print(table)

    if result.dense is not None:
        dense = result.dense
        table = Table(
            title="Dense index" + (" (dry run - nothing was sent)" if dense.dry_run else ""),
            show_header=False,
            title_justify="left",
        )
        table.add_column("metric", style="bold")
        table.add_column("value")
        table.add_row("already embedded", f"{dense.already_embedded:,}")
        table.add_row("embedded this run", f"{dense.embedded:,}")
        table.add_row("estimated tokens", f"{dense.estimated_tokens:,}")
        table.add_row("longest chunk (chars)", f"{dense.longest_chunk_chars:,}")
        if dense.api_calls:
            table.add_row("Bedrock calls", str(dense.api_calls))
        table.add_row("vectors in store", f"{dense.total_vectors:,}")
        if dense.skipped_reason:
            table.add_row("skipped", dense.skipped_reason)
        console.print(table)

    if result.chunk_report.failed:
        failures = Table(title="Works that FAILED to parse", title_justify="left")
        failures.add_column("title", overflow="fold")
        failures.add_column("reason", style="red", overflow="fold")
        for work in result.chunk_report.failed:
            failures.add_row(work.title, work.failure or "-")
        console.print(failures)


def _result_as_dict(result: Result) -> dict[str, object]:
    chunk = result.chunk
    return {
        "rank": result.rank,
        "score": round(result.score, 6),
        "retriever": result.retriever,
        "chunk_id": chunk.chunk_id,
        "play": chunk.play,
        "act": chunk.act,
        "scene": chunk.scene,
        "location": chunk.location,
        "speaker": chunk.speaker,
        "characters_present": list(chunk.characters_present),
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "text": chunk.text,
    }


def _render_results(query: str, retriever: str, results: list[Result], *, full: bool) -> None:
    console.print(f"\n[bold]{len(results)} result(s)[/] for [cyan]{query!r}[/] via {retriever}\n")
    for result in results:
        chunk = result.chunk
        header = " | ".join(
            part for part in (chunk.play, chunk.act, chunk.scene, chunk.location) if part
        )
        console.print(f"[bold cyan]{result.rank}. {header}[/]")
        meta = f"  score={result.score:.3f}  {chunk.chunk_id}  tokens~{chunk.token_estimate}"
        if chunk.speaker:
            meta += f"  speaker={chunk.speaker}"
        console.print(f"[dim]{meta}[/]")
        body = chunk.text if full else _extract(chunk.text, 480)
        console.print(body)
        console.print("[dim]" + "-" * 78 + "[/]\n")


def _extract(text: str, limit: int) -> str:
    """Show the head of a chunk, cut at a line boundary rather than mid-word."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    cut = head.rfind("\n")
    return (head[:cut] if cut > limit // 2 else head) + "\n[...]"


# --------------------------------------------------------------- evaluation --


def _chunk_store(config: Config) -> ChunkStore:
    return ChunkStore(
        config.index.dir,
        chunks_filename=config.index.chunks_filename,
        meta_filename=config.index.meta_filename,
    )


@golden_app.command("add")
def golden_add(
    query: Annotated[str, typer.Argument(help="The query to label.")],
    query_type: Annotated[
        QueryType, typer.Option("--type", "-t", help="semantic or lexical.")
    ] = QueryType.SEMANTIC,
    using: Annotated[
        list[str] | None,
        typer.Option(
            "--using",
            "-u",
            help="Configurations to draw candidates from. Repeatable. Default: all built.",
        ),
    ] = None,
    relevant: Annotated[
        str | None,
        typer.Option(
            "--relevant",
            "-r",
            help="Non-interactive selection, e.g. 1,3-5. Prompts if omitted.",
        ),
    ] = None,
    show: Annotated[
        int | None, typer.Option("--show", help="How many candidates to display.")
    ] = None,
    play: Annotated[str | None, typer.Option("--play", help="Filter candidates.")] = None,
    note: Annotated[str, typer.Option("--note", help="Why these chunks.")] = "",
    golden_path: Annotated[
        Path | None, typer.Option("--golden", help="Golden file to append to.")
    ] = None,
) -> None:
    """Search, show candidates, and append the ones you mark to the golden set.

    Candidates are drawn from **every built configuration** by default and
    merged by reciprocal rank fusion, because labelling only what one retriever
    surfaces biases the golden set towards it -- and the bias is not symmetric:
    label a semantic query from BM25's candidates alone and the right answer
    may simply never appear, so it never gets marked relevant, and every
    configuration then looks worse than it is on that query.

    Each candidate shows which configurations found it, so a chunk only one arm
    surfaced is visible as such rather than looking like consensus.
    """
    config = _bootstrap()
    path = golden_path or config.eval.golden_path
    limit = show or config.eval.builder_page_size
    filters = {"play": play} if play else None

    try:
        if using:
            arms = build_retrievers(config, using)
            unavailable: dict[str, str] = {}
        else:
            arms, unavailable = available_retrievers(config)
    except (UnknownRetrieverError, IndexNotBuiltError, IndexStaleError) as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    if not arms:
        console.print("[bold red]No retrieval configuration is built.[/] Run `scriptrag index`.")
        raise typer.Exit(code=2)
    for name, reason in unavailable.items():
        console.print(f"[dim]not drawing from {name}: {reason}[/]")

    try:
        results = _merged_candidates(arms, query, limit, filters, config)
    except (RerankError, EmbeddingError, VectorStoreError) as exc:
        console.print(f"[bold red]Bedrock error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    if not results:
        console.print(f"[yellow]No candidates for[/] {query!r} - nothing to label.")
        raise typer.Exit(code=1)

    console.print(f"[dim]candidates from: {', '.join(sorted(arms))}[/]")
    _render_candidates(query, results)

    raw = relevant
    if raw is None:
        console.print(
            "[bold]Which are relevant?[/] e.g. [cyan]1,3-5[/] - or [cyan]none[/] to abandon."
        )
        raw = typer.prompt("relevant", default="none")

    try:
        selection = parse_selection(raw, len(results))
        entry = build_query(
            query=query,
            query_type=query_type,
            results=results,
            selection=selection,
            filters=filters,
            note=note,
        )
        append_golden(path, entry)
    except (SelectionError, GoldenSetError) as exc:
        console.print(f"[bold red]Not added:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Added[/] {entry.query_id} "
        f"({entry.query_type.value}, {len(entry.relevant_chunk_ids)} relevant) to {path}"
    )


def _merged_candidates(
    arms: dict[str, Retriever],
    query: str,
    limit: int,
    filters: dict[str, Any] | None,
    config: Config,
) -> list[Result]:
    """Candidates from every arm, merged by RRF and renumbered.

    Reuses the same fusion the hybrid retriever uses, so the ordering a person
    labels against is the same ordering the system would produce -- rather than
    a second, subtly different merge invented for the builder.
    """
    if len(arms) == 1:
        return next(iter(arms.values())).search(query, k=limit, filters=filters)

    # Each arm is asked for the full page: a chunk only one arm finds should
    # still be labellable, which is the entire point of merging.
    per_arm = {name: arm.search(query, k=limit, filters=filters) for name, arm in arms.items()}
    by_id = {r.chunk_id: r for results in per_arm.values() for r in results}

    fused = reciprocal_rank_fusion(per_arm, k=config.retrieval.rrf_k)
    return [
        Result(
            chunk=by_id[item.chunk_id].chunk,
            score=item.score,
            rank=rank,
            retriever="+".join(sorted(arms)),
            component_ranks=item.component_ranks,
        )
        for rank, item in enumerate(fused[:limit], start=1)
    ]


@golden_app.command("list")
def golden_list(
    golden_path: Annotated[Path | None, typer.Option("--golden")] = None,
) -> None:
    """Show the golden set."""
    config = _bootstrap()
    path = golden_path or config.eval.golden_path
    try:
        queries = load_golden(path)
    except GoldenSetError as exc:
        console.print(f"[bold red]Golden set error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    table = Table(title=f"Golden set - {path}", title_justify="left")
    table.add_column("query_id", overflow="fold")
    table.add_column("type")
    table.add_column("query", overflow="fold")
    table.add_column("relevant", justify="right")
    for entry in queries:
        table.add_row(
            entry.query_id,
            entry.query_type.value,
            entry.query,
            str(len(entry.relevant_chunk_ids)),
        )
    console.print(table)
    counts = counts_by_type(queries)
    console.print(
        f"{len(queries)} queries - " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    )


@golden_app.command("import")
def golden_import(
    candidates_path: Annotated[
        Path, typer.Argument(help="JSONL written against eval/GOLDEN_SET_PROMPT.md.")
    ],
    golden_path: Annotated[
        Path | None, typer.Option("--golden", help="Golden file to write.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Report what would be imported and stop.")
    ] = False,
    append: Annotated[
        bool, typer.Option("--append", help="Add to the golden file instead of replacing it.")
    ] = False,
    allow_partial: Annotated[
        bool,
        typer.Option(
            "--allow-partial",
            help="Keep a query when some of its locators resolved but others did not.",
        ),
    ] = False,
) -> None:
    """Import queries written elsewhere, resolving locators to chunk ids.

    Every locator is checked against the corpus, so a misremembered line or a
    phrase common to several passages is rejected here rather than becoming a
    golden answer that every configuration silently fails. A wrong label is
    worse than no label: it looks like a retrieval problem forever.
    """
    config = _bootstrap()
    path = golden_path or config.eval.golden_path

    try:
        candidates = read_candidates(candidates_path)
        chunks = _chunk_store(config).read_chunks()
    except (GoldenSetError, IndexNotBuiltError) as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    resolutions = resolve(candidates, chunks)
    kept = [r for r in resolutions if r.ok or (allow_partial and r.chunk_ids)]
    dropped = [r for r in resolutions if r not in kept]

    _render_import(resolutions, summarise(resolutions))

    if not kept:
        console.print("[bold red]Nothing could be verified; the golden file is unchanged.[/]")
        raise typer.Exit(code=1)

    if dry_run:
        console.print(f"\n[yellow]Dry run:[/] {len(kept)} would be written to {path}")
        return

    if not append and path.exists():
        path.unlink()
    for resolution in kept:
        try:
            append_golden(path, resolution.to_golden())
        except GoldenSetError as exc:
            console.print(f"[yellow]Skipped:[/] {exc}")

    console.print(f"\n[green]Wrote[/] {len(kept)} queries to {path}")
    if dropped:
        console.print(
            f"[yellow]{len(dropped)} rejected[/] - fix the locators and re-import, "
            f"or accept a smaller set."
        )


def _render_import(resolutions: list[Resolution], counts: dict[str, int]) -> None:
    summary = Table(title="Import", show_header=False, title_justify="left")
    summary.add_column("metric", style="bold")
    summary.add_column("value")
    summary.add_row("queries read", str(counts["total"]))
    summary.add_row("verified", str(counts["accepted"]))
    summary.add_row("rejected", str(counts["rejected"]))
    summary.add_row("  by type", f"lexical={counts['lexical']}, semantic={counts['semantic']}")
    summary.add_row("multi-answer", str(counts["multi_answer"]))
    summary.add_row("with warnings", str(counts["with_warnings"]))
    console.print(summary)

    rejected = [r for r in resolutions if not r.ok]
    if rejected:
        table = Table(title="Rejected - locator could not be verified", title_justify="left")
        table.add_column("query", overflow="fold")
        table.add_column("why", style="red", overflow="fold")
        for resolution in rejected:
            table.add_row(resolution.candidate.query, "; ".join(resolution.problems))
        console.print(table)

    flagged = [r for r in resolutions if r.ok and r.warnings]
    if flagged:
        table = Table(title="Verified, but the stated location disagrees", title_justify="left")
        table.add_column("query", overflow="fold")
        table.add_column("note", style="yellow", overflow="fold")
        for resolution in flagged:
            table.add_row(resolution.candidate.query, "; ".join(resolution.warnings))
        console.print(table)


@golden_app.command("validate")
def golden_validate(
    golden_path: Annotated[Path | None, typer.Option("--golden")] = None,
) -> None:
    """Check every golden chunk id still exists in the index."""
    config = _bootstrap()
    path = golden_path or config.eval.golden_path
    try:
        queries = load_golden(path)
        known = {chunk.chunk_id for chunk in _chunk_store(config).read_chunks()}
    except (GoldenSetError, IndexNotBuiltError) as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    problems = validate(queries, known)
    if not problems:
        console.print(
            f"[green]OK[/] - {len(queries)} queries, every relevant chunk id is in the index."
        )
        return

    table = Table(title="Golden queries pointing at chunks that no longer exist")
    table.add_column("query", overflow="fold")
    table.add_column("missing chunk ids", style="red", overflow="fold")
    for problem in problems:
        table.add_row(problem.query, ", ".join(problem.missing_chunk_ids))
    console.print(table)
    console.print(
        "[yellow]These would score zero for every configuration, which looks like a "
        "retrieval problem but is a bookkeeping one.[/]"
    )
    raise typer.Exit(code=1)


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Port to listen on.")] = 8000,
    reload: Annotated[
        bool, typer.Option("--reload", help="Restart on code changes, for development.")
    ] = False,
) -> None:
    """Serve the chat front end over the retrieval path.

    Binds to localhost by default. This exposes the whole corpus and, on the
    dense and reranked paths, spends money per query -- neither is something to
    put on a public interface without thinking about it first.
    """
    _bootstrap()
    try:
        from scriptrag.serve.app import run
    except ImportError as exc:  # pragma: no cover - depends on install extras
        console.print(
            "[bold red]Error:[/] the web dependencies are not installed. "
            "Run [bold]uv sync --all-groups[/] and try again."
        )
        raise typer.Exit(code=2) from exc

    console.print(f"[green]scriptrag[/] serving on [bold]http://{host}:{port}[/]")
    try:
        run(host, port, reload=reload)
    except IndexNotBuiltError as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(code=2) from exc


@app.command("eval")
def run_eval(
    configurations: Annotated[
        list[str] | None,
        typer.Option("--config", "-C", help="Which retrievers to run. Repeatable."),
    ] = None,
    golden_path: Annotated[Path | None, typer.Option("--golden")] = None,
    out_dir: Annotated[Path | None, typer.Option("--out", help="Where to write results.")] = None,
) -> None:
    """Evaluate every retrieval configuration against the golden set."""
    config = _bootstrap()
    path = golden_path or config.eval.golden_path
    results_dir = out_dir or config.eval.results_dir

    skipped: dict[str, str] = {}
    try:
        queries = load_golden(path)
        if configurations:
            retrievers = build_retrievers(config, configurations)
        else:
            # Evaluate what is actually built, and say what was left out.
            retrievers, skipped = available_retrievers(config)
        store = _chunk_store(config)
        known = {chunk.chunk_id for chunk in store.read_chunks()}
        meta = store.read_meta()
    except (GoldenSetError, UnknownRetrieverError) as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(code=2) from exc
    except (IndexNotBuiltError, IndexStaleError) as exc:
        console.print(f"[bold red]Index error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    # A stale golden id scores zero forever and looks like a retrieval failure.
    # Refusing to run is the only way that does not quietly bias the numbers.
    if problems := validate(queries, known):
        console.print(
            f"[bold red]{len(problems)} golden quer(ies) reference chunks that are not "
            f"in the index.[/] Run `scriptrag golden validate` for details."
        )
        raise typer.Exit(code=2)

    if not retrievers:
        console.print("[bold red]No retrieval configuration could be built.[/]")
        for name, reason in skipped.items():
            console.print(f"  [yellow]{name}[/]: {reason}")
        raise typer.Exit(code=2)

    for name, reason in skipped.items():
        console.print(f"[yellow]Skipping {name}:[/] {reason}")

    harness = EvalHarness(
        config,
        retrievers,
        queries,
        index_fingerprint=meta.fingerprint,
        golden_path=str(path),
    )
    run = harness.run()
    run_dir = write_run(run, results_dir, k_values=config.eval.k_values, ndcg_k=config.eval.ndcg_k)

    _render_eval(run, config)
    console.print(f"\nWritten to [bold]{run_dir}[/]")


def _render_candidates(query: str, results: list[Result]) -> None:
    console.print(f"\n[bold]{len(results)} candidates[/] for [cyan]{query!r}[/]\n")
    for result in results:
        chunk = result.chunk
        header = " | ".join(
            part for part in (chunk.play, chunk.act, chunk.scene, chunk.location) if part
        )
        console.print(f"[bold cyan]{result.rank:>3}.[/] {header}")
        # Which arms found this, and where. A chunk only one arm surfaced looks
        # identical to consensus without it.
        found_by = (
            "  ".join(f"{name}#{rank}" for name, rank in result.component_ranks) or result.retriever
        )
        console.print(f"[dim]     {chunk.chunk_id}  score={result.score:.3f}  {found_by}[/]")
        console.print("     " + _extract(chunk.text, 220).replace("\n", "\n     "))
        console.print()


def _aggregate_table(run: EvalRun, names: list[str], title: str, query_type: str | None) -> Table:
    table = Table(title=title, title_justify="left")
    table.add_column("configuration", style="bold")
    table.add_column("n", justify="right")
    for name in names:
        table.add_column(name, justify="right")
    table.add_column("p50 ms", justify="right")
    table.add_column("p95 ms", justify="right")

    for result in run.results:
        aggregate = result.overall if query_type is None else result.by_type.get(query_type)
        if aggregate is None:
            continue
        table.add_row(
            result.retriever,
            str(aggregate.n_queries),
            *[f"{aggregate.metrics[name]:.3f}" for name in names],
            f"{aggregate.latency_p50_ms:.1f}",
            f"{aggregate.latency_p95_ms:.1f}",
        )
    return table


def _render_eval(run: EvalRun, config: Config) -> None:
    names = metric_names(config.eval.k_values, config.eval.ndcg_k)
    console.print(_aggregate_table(run, names, "Overall", None))
    for query_type in sorted({t for r in run.results for t in r.by_type}):
        console.print(_aggregate_table(run, names, f"{query_type.title()} queries", query_type))
