# Common commands. Install the runner once with: uv tool install rust-just
# Every recipe is a one-line `uv run ...`, so you can always run it directly
# instead -- see the README.

default:
    @just --list

# Create/refresh the virtualenv from pyproject.toml.
install:
    uv sync --all-groups

# Run the test suite.
test:
    uv run pytest

test-cov:
    uv run pytest --cov=scriptrag --cov-report=term-missing

# Static analysis.
typecheck:
    uv run mypy

lint:
    uv run ruff check src tests

fmt:
    uv run ruff format src tests
    uv run ruff check --fix src tests

# Everything CI would run.
check: lint typecheck test

# Pipeline commands.
config:
    uv run scriptrag config

ingest *ARGS:
    uv run scriptrag ingest {{ARGS}}

# Re-split the container into Source/works/ (one file per work).
export-works *ARGS:
    uv run scriptrag export-works {{ARGS}}

# Parse the corpus into chunks and print parse statistics.
chunk *ARGS:
    uv run scriptrag chunk {{ARGS}}

# Build the retrieval indexes (idempotent; --force to rebuild).
index *ARGS:
    uv run scriptrag index {{ARGS}}

# Report what embedding would cost, without spending anything.
index-dry-run:
    uv run scriptrag index --dense --dry-run

# Build the vector index via Bedrock. THIS COSTS MONEY.
index-dense:
    uv run scriptrag index --dense

# Search the corpus, e.g. just search "the quality of mercy"
search *ARGS:
    uv run scriptrag search {{ARGS}}

# Evaluate every retrieval configuration against the golden set.
eval *ARGS:
    uv run scriptrag eval {{ARGS}}

# Golden set: add / list / validate / import.
golden *ARGS:
    uv run scriptrag golden {{ARGS}}

# Run the evaluation against the shipped example golden set.
eval-example:
    uv run scriptrag eval --golden eval/golden.example.jsonl

cache-clear:
    uv run scriptrag cache-clear
