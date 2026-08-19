"""The evaluation harness: golden set, metrics, runs and reports."""

from scriptrag.eval.builder import SelectionError, build_query, parse_selection
from scriptrag.eval.golden import (
    GoldenQuery,
    GoldenSetError,
    QueryType,
    append_golden,
    counts_by_type,
    load_golden,
    make_query_id,
    validate,
)
from scriptrag.eval.harness import EvalHarness, EvalRun, QueryOutcome, metric_names
from scriptrag.eval.importer import (
    Candidate,
    Resolution,
    read_candidates,
    resolve,
    summarise,
)
from scriptrag.eval.metrics import (
    dcg_at_k,
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    success_at_k,
)
from scriptrag.eval.report import render_markdown, write_run

__all__ = [
    "Candidate",
    "EvalHarness",
    "EvalRun",
    "GoldenQuery",
    "GoldenSetError",
    "QueryOutcome",
    "QueryType",
    "Resolution",
    "SelectionError",
    "append_golden",
    "build_query",
    "counts_by_type",
    "dcg_at_k",
    "load_golden",
    "make_query_id",
    "mean",
    "metric_names",
    "ndcg_at_k",
    "parse_selection",
    "percentile",
    "read_candidates",
    "recall_at_k",
    "reciprocal_rank",
    "render_markdown",
    "resolve",
    "success_at_k",
    "summarise",
    "validate",
    "write_run",
]
