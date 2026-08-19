"""Single source of truth for every tunable value in the system.

Nothing in this package should hard-code a model id, a token budget, a `k`, or a
fusion weight. If a number can reasonably be changed, it lives here and is
reachable from :func:`get_config`.

Values are layered: defaults below < ``.env`` file < process environment.
Environment variables use the ``SCRIPTRAG_`` prefix and ``__`` to descend into a
section, e.g. ``SCRIPTRAG_CHUNKING__MAX_TOKENS=900``.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SourceKind = Literal["local", "s3"]


class AWSConfig(BaseModel):
    """Credentials are *never* read from here -- boto3's own chain handles that.

    This section only carries the knobs boto3 cannot infer: which region hosts
    the Bedrock models, and an optional named profile.
    """

    region: str = "us-east-1"
    profile: str | None = None
    #: Bedrock lives in a different region from S3 in plenty of real setups.
    bedrock_region: str | None = None

    @property
    def resolved_bedrock_region(self) -> str:
        return self.bedrock_region or self.region


class SourceConfig(BaseModel):
    """Where raw script files come from.

    ``kind="local"`` reads a directory tree; ``kind="s3"`` reads a bucket/prefix.
    Both are behind the same ``DocumentSource`` protocol so the rest of the
    pipeline cannot tell the difference.
    """

    kind: SourceKind = "local"
    #: Default corpus is the split-out per-work files, not the container that
    #: produced them -- see `scriptrag export-works`. One work per object is
    #: also the shape this takes in S3.
    local_dir: Path = PROJECT_ROOT / "Source" / "works"
    s3_bucket: str | None = None
    s3_prefix: str = ""
    #: Only these suffixes are treated as candidate scripts.
    suffixes: tuple[str, ...] = (".txt",)
    #: Descend into subdirectories. Off when a directory contains both a
    #: container and its split output, which would otherwise be ingested twice.
    recursive: bool = True

    @model_validator(mode="after")
    def _check_s3_settings(self) -> SourceConfig:
        if self.kind == "s3" and not self.s3_bucket:
            msg = "source.kind is 's3' but source.s3_bucket is unset (SCRIPTRAG_SOURCE__S3_BUCKET)"
            raise ValueError(msg)
        return self


class CacheConfig(BaseModel):
    """Local disk cache so a re-run does not re-download the corpus."""

    dir: Path = PROJECT_ROOT / ".cache" / "corpus"
    #: When False, every run re-fetches from the source (useful for debugging).
    enabled: bool = True
    #: Re-fetch even on a cache hit; the cache is still written.
    force_refresh: bool = False


class IngestConfig(BaseModel):
    """Rules for deciding a downloaded file is usable at all."""

    #: Source *files* smaller than this after cleaning are skipped.
    min_chars: int = 2_000
    #: Individual *works* smaller than this are skipped. Lower than min_chars
    #: because a short poem is legitimate where a short play file is not.
    min_work_chars: int = 500
    #: Decoding is attempted in this order before a file is declared malformed.
    encodings: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
    #: Project Gutenberg wraps texts in licence boilerplate that would otherwise
    #: be chunked and embedded as if it were dialogue.
    strip_gutenberg_boilerplate: bool = True
    #: Normalise CRLF/CR to LF and strip zero-width characters.
    normalise_whitespace: bool = True


class ChunkingConfig(BaseModel):
    """Populated now so the values are reviewable; used from step 2 onward."""

    #: Soft ceiling for a scene chunk before it is split on speaker turns.
    max_tokens: int = 800
    #: A split scene fragment below this is merged back into its neighbour.
    min_tokens: int = 120
    #: Speaker turns shared between consecutive parts of a split scene.
    #: Zero by default so chunks are disjoint: overlapping text makes it
    #: ambiguous which chunk a golden query should mark relevant, and the
    #: evaluation matters more here than the marginal recall win.
    overlap_turns: int = 0
    #: Rough chars-per-token divisor used for budgeting without a tokenizer.
    chars_per_token: float = 4.0


class IndexConfig(BaseModel):
    """Where indexes live and how they are built."""

    dir: Path = PROJECT_ROOT / ".index"
    #: Canonical chunk record, shared by every index and by the golden set.
    chunks_filename: str = "chunks.jsonl"
    #: Fingerprint and provenance, so an eval run can name the index it used.
    meta_filename: str = "index_meta.json"
    bm25_filename: str = "bm25.pkl"
    #: BM25 term-frequency saturation. 1.5 is the Okapi default.
    bm25_k1: float = 1.5
    #: BM25 length normalisation. 0.75 is the Okapi default.
    bm25_b: float = 0.75
    lancedb_dir_name: str = "lancedb"
    lancedb_table: str = "chunks"
    #: Fingerprint and model provenance for the vector index, so a corpus or
    #: model change invalidates it instead of being answered from stale vectors.
    dense_meta_filename: str = "dense_meta.json"
    #: embed-v4 rather than embed-english-v3, for one hard reason: Bedrock's
    #: v3 endpoint rejects any single text over **2048 characters**, and scene
    #: chunks run to roughly 3,500. Using v3 would mean either truncating a
    #: third of the corpus or re-chunking smaller -- and re-chunking changes
    #: every chunk id, which would orphan the golden set.
    embed_model_id: str = "cohere.embed-v4:0"
    embed_dimensions: int = 1536
    #: Per-text character ceiling to check before spending anything. 0 disables
    #: the check. Set to 2048 if you switch back to an embed-v3 model.
    embed_max_chars_per_text: int = 0
    #: Cohere's Bedrock endpoint accepts at most 96 texts per call, whichever
    #: model: 128 is rejected outright.
    embed_batch_size: int = 96
    embed_max_retries: int = 6
    embed_base_backoff_seconds: float = 0.5
    #: Ceiling on a single backoff sleep, so a long throttle cannot stall for
    #: minutes on one attempt.
    embed_max_backoff_seconds: float = 20.0
    #: Cohere v3 embeddings are asymmetric: documents and queries must be
    #: embedded with different input types or retrieval quality drops sharply.
    embed_input_type_document: str = "search_document"
    embed_input_type_query: str = "search_query"
    #: What to do with a chunk longer than the model context. "END" keeps the
    #: head, which is where a scene's heading and opening action live.
    embed_truncate: str = "END"
    #: Cohere v3 vectors are unit-normalised, so cosine is the right metric.
    vector_metric: str = "cosine"


class RetrievalConfig(BaseModel):
    """Populated now so the values are reviewable; used from step 3 onward."""

    default_k: int = 10
    #: How deep each arm of the hybrid retriever goes before fusion.
    fusion_candidate_k: int = 50
    #: RRF smoothing constant; 60 is the value from the original RRF paper.
    rrf_k: float = 60.0
    rrf_weight_bm25: float = 1.0
    rrf_weight_dense: float = 1.0
    #: How many candidates the reranker sees. A cross-encoder can only
    #: reorder what it is given, so this is the ceiling on what reranking can
    #: fix -- and the main cost knob, since it is priced per document.
    #:
    #: 20 rather than 50: measured on the golden set, the two produce
    #: *identical* metrics while 20 cuts latency by ~28% and cost by 60%. That
    #: was 13 queries, though, and a smaller pool can only ever hurt recall or
    #: tie -- re-run the sweep when the golden set grows.
    rerank_top_n: int = 20
    rerank_model_id: str = "cohere.rerank-v3-5:0"
    rerank_max_retries: int = 6
    rerank_base_backoff_seconds: float = 0.5
    rerank_max_backoff_seconds: float = 20.0
    #: Prepend play/act/scene to each chunk before reranking.
    #:
    #: On, because it measurably helps: semantic MRR 0.458 -> 0.550 and
    #: success@10 0.667 -> 0.833, with lexical unchanged at a perfect 1.000.
    #: A bare mid-scene chunk gives a cross-encoder no idea which play it is
    #: from, and "the two brothers argue about the inheritance" went from
    #: missing entirely to rank 10 once it did.
    #:
    #: The cost is that the reranker judges text the index never contained, so
    #: its score is a little less comparable with the arms it is measured
    #: against. Measured on 13 queries -- re-check as the golden set grows.
    rerank_include_metadata: bool = True
    #: Which retriever `reranked` wraps by default. Hybrid, because a reranker
    #: cannot recover a chunk that was never retrieved, and hybrid has the
    #: widest pool.
    rerank_wraps: str = "hybrid"


class EvalConfig(BaseModel):
    """The evaluation harness: where the golden set lives and what is measured."""

    golden_path: Path = PROJECT_ROOT / "eval" / "golden.jsonl"
    results_dir: Path = PROJECT_ROOT / "eval" / "results"
    #: Recall and success are reported at each of these depths.
    k_values: tuple[int, ...] = (1, 5, 10)
    ndcg_k: int = 10
    #: Pinned and recorded in every result file so a run can be reproduced.
    seed: int = 20240817
    #: Candidates shown per page by the golden-set builder CLI.
    builder_page_size: int = 20
    #: Times each query is issued. The reported latency is the median of these,
    #: which keeps a single scheduler hiccup from becoming the p95 of the run.
    latency_repeats: int = 3


class LoggingConfig(BaseModel):
    level: str = "INFO"
    #: "console" is human-readable; "json" is for piping into anything else.
    format: Literal["console", "json"] = "console"


class Config(BaseSettings):
    """Root config object. Get one via :func:`get_config`."""

    model_config = SettingsConfigDict(
        env_prefix="SCRIPTRAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    aws: AWSConfig = Field(default_factory=AWSConfig)
    source: SourceConfig = Field(default_factory=SourceConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


@functools.lru_cache(maxsize=1)
def get_config() -> Config:
    """Process-wide config singleton.

    Cached so that CLI commands, services and tests all observe the same object.
    Call :meth:`get_config.cache_clear` in tests that mutate the environment.
    """
    return Config()
