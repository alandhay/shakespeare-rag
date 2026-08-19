"""Turning an evaluation run into a markdown table and a raw JSON record.

Two artefacts, for two different jobs:

* ``results.md`` -- the comparison table, for reading and pasting.
* ``per_query.json`` -- every query's retrieved ids, ranks, timings and
  provenance, for finding out *why* a number is what it is. Averages hide the
  interesting cases; the raw file is where a bad query is diagnosed.

Both are written into one directory per run, named for the timestamp and the
index fingerprint, so results from different corpora can never be confused for
each other.
"""

from __future__ import annotations

import json
from pathlib import Path

from scriptrag.eval.harness import Aggregate, EvalRun, metric_names
from scriptrag.logging import get_logger

log = get_logger(__name__)

RESULTS_FILENAME = "results.md"
PER_QUERY_FILENAME = "per_query.json"
#: Rewritten each run so there is always a stable path to the newest results.
LATEST_FILENAME = "latest.md"


def _row(label: str, aggregate: Aggregate, names: list[str]) -> str:
    cells = [f"{aggregate.metrics[name]:.3f}" for name in names]
    return (
        f"| {label} | {aggregate.n_queries} | "
        + " | ".join(cells)
        + f" | {aggregate.latency_p50_ms:.1f} | {aggregate.latency_p95_ms:.1f} |"
    )


def render_markdown(run: EvalRun, k_values: tuple[int, ...], ndcg_k: int) -> str:
    """Render the comparison table and the notable per-query failures."""
    names = metric_names(k_values, ndcg_k)
    header = (
        "| configuration | n | "
        + " | ".join(names)
        + " | p50 ms | p95 ms |"
    )
    divider = "|" + "---|" * (len(names) + 4)

    lines: list[str] = [
        "# Retrieval evaluation",
        "",
        f"**Run** `{run.run_id}`  ",
        f"**Index fingerprint** `{run.provenance['index_fingerprint']}`  ",
        f"**Golden set** `{run.provenance['golden_path']}` "
        f"({run.provenance['n_golden_queries']} queries)  ",
        f"**Retrieval depth** {run.provenance['retrieval_depth']} · "
        f"**seed** {run.provenance['seed']} · "
        f"**latency repeats** {run.provenance['latency_repeats']}",
        "",
        "Recall is the fraction of the relevant set retrieved, so Recall@1 is capped",
        "at 1/|relevant| for a query with several right answers. Success@k is 1.0 if",
        "*any* relevant chunk appears in the top k, and is the more readable number",
        "at shallow depths. Both are reported because they answer different questions.",
        "",
        "## Overall",
        "",
        header,
        divider,
    ]

    for result in run.results:
        if result.overall:
            lines.append(_row(result.retriever, result.overall, names))

    query_types = sorted({t for r in run.results for t in r.by_type})
    for query_type in query_types:
        lines += ["", f"## {query_type.title()} queries", "", header, divider]
        for result in run.results:
            if (aggregate := result.by_type.get(query_type)) is not None:
                lines.append(_row(result.retriever, aggregate, names))

    lines += _failure_section(run)
    lines += ["", "## Provenance", "", "```json", json.dumps(run.provenance, indent=2), "```", ""]
    return "\n".join(lines)


def _failure_section(run: EvalRun) -> list[str]:
    """List queries where a configuration found nothing in the retrieved depth.

    The table says how well things went on average; this says which queries to
    look at first, which is what actually leads to an improvement.
    """
    lines: list[str] = ["", "## Queries with no relevant chunk retrieved", ""]
    any_failures = False
    for result in run.results:
        failures = [o for o in result.outcomes if o.first_relevant_rank is None]
        if not failures:
            continue
        any_failures = True
        lines += [f"**{result.retriever}** — {len(failures)} of {len(result.outcomes)}", ""]
        lines += [f"- `{o.query_type}` {o.query!r}" for o in failures]
        lines.append("")
    if not any_failures:
        lines += ["Every configuration retrieved at least one relevant chunk for every query.", ""]
    return lines


def write_run(run: EvalRun, results_dir: Path, *, k_values: tuple[int, ...], ndcg_k: int) -> Path:
    """Write both artefacts into a per-run directory. Returns that directory."""
    run_dir = results_dir / run.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    markdown = render_markdown(run, k_values, ndcg_k)
    (run_dir / RESULTS_FILENAME).write_text(markdown, encoding="utf-8", newline="\n")
    (run_dir / PER_QUERY_FILENAME).write_text(
        json.dumps(run.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    # A copy rather than a symlink: symlinks need elevation on Windows.
    (results_dir / LATEST_FILENAME).write_text(markdown, encoding="utf-8", newline="\n")

    log.info("eval.written", run_dir=str(run_dir), configurations=len(run.results))
    return run_dir
