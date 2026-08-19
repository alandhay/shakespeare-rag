# scriptrag

[![CI](https://github.com/alandhay/shakespeare-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/alandhay/shakespeare-rag/actions/workflows/ci.yml)

Retrieval over a corpus of theatrical scripts — the complete works of
Shakespeare as unstructured text — built to answer two different kinds of
question with two different strategies, and, more importantly, to **measure**
which one actually wins.

| Query class | Example | Expected winner |
|---|---|---|
| Semantic | *"the scene where the two brothers argue about the inheritance"* | dense |
| Lexical  | *"the line about the quality of mercy"* | BM25 |

**The evaluation harness is the primary deliverable, not the retriever.** Four
retrieval configurations — BM25, dense, hybrid RRF, and reranked — are built so
they can be compared on identical terms against a golden set, with Recall@k,
MRR, nDCG@10 and latency percentiles broken down by query type.

No LangChain, no LlamaIndex. The retrieval path is hand-rolled end to end, so
every line of it can be explained.

> **The most useful thing this project produced was a conclusion it took back.**
> On a 13-query golden set, dense beat reranking on semantic queries and I
> recommended routing by query type. On 50 queries the ordering reverses and
> routing would make the system worse. Nothing in the code changed. See
> [What went wrong](#what-went-wrong).

**If you read one other thing:** [docs/index.html](docs/index.html) is a
self-contained page covering the same ground visually, including a primer on the
concepts for readers new to retrieval.

---

## Contents

- [Results](#results)
- [Quick start](#quick-start)
- [The corpus](#the-corpus)
- [Commands](#commands)
- [How it fits together](#how-it-fits-together)
- [Architecture](#architecture)
- [Ingestion](#ingestion--one-document-per-work)
- [Chunking](#chunking--a-scene-is-the-unit-of-retrieval)
- [Indexing](#indexing--one-analysis-chain-two-indexes)
- [The four retrieval configurations](#the-four-retrieval-configurations)
- [The two Cohere models](#the-two-cohere-models)
- [The evaluation harness](#the-evaluation-harness)
- [The golden set](#the-golden-set)
- [Testing and CI](#testing-and-ci)
- [The chat front end](#the-chat-front-end)
- [What went wrong](#what-went-wrong)
- [What I would do next](#what-i-would-do-next)
- [The written record](#the-written-record)
- [Corpus provenance and licence](#corpus-provenance-and-licence)

---

## Results

```bash
uv run scriptrag eval -C bm25 -C dense -C hybrid -C reranked
```

**50 golden queries** (24 lexical, 26 semantic), written by a separate system
against [`eval/GOLDEN_SET_PROMPT.md`](eval/GOLDEN_SET_PROMPT.md) and verified
locator-by-locator against the corpus. 2,067 chunks, fingerprint
`d4cbc43cf1a53b2a`.

### Overall

| configuration | recall@1 | recall@10 | MRR | nDCG@10 | p50 | p95 |
|---|---|---|---|---|---|---|
| bm25 | 0.440 | 0.660 | 0.523 | 0.557 | **16 ms** | 22 ms |
| dense | 0.460 | 0.800 | 0.563 | 0.620 | 280 ms | 402 ms |
| hybrid | 0.460 | 0.820 | 0.570 | 0.630 | 303 ms | 430 ms |
| **reranked** | **0.680** | **0.900** | **0.774** | **0.806** | 763 ms | 1,010 ms |

### By query type

| | lexical MRR | lexical nDCG@10 | semantic MRR | semantic nDCG@10 |
|---|---|---|---|---|
| bm25 | 0.821 | 0.854 | 0.249 | 0.283 |
| dense | 0.687 | 0.711 | 0.449 | 0.536 |
| hybrid | 0.771 | 0.815 | 0.384 | 0.459 |
| **reranked** | **1.000** | **1.000** | **0.565** | **0.627** |

| | answered at rank 1 | found in top 10 | missed entirely |
|---|---|---|---|
| bm25 | 22 / 50 | 33 | 17 |
| dense | 23 / 50 | 40 | 10 |
| hybrid | 23 / 50 | 41 | 9 |
| **reranked** | **34 / 50** | **45** | **5** |

### What the numbers say

**The original hypothesis holds, clearly.** BM25 beats dense on lexical queries
(MRR 0.821 vs 0.687); dense beats BM25 on semantic ones (0.449 vs 0.249, a 1.8×
gap). Each tool is better at the job it was built for.

**Reranking is perfect on lexical queries.** All 24 return at rank 1 — recall,
success, MRR and nDCG@10 all exactly 1.000. A cross-encoder reading query and
passage together is simply better at judging whether a passage contains a
particular line than any bag-of-words or bi-encoder can be.

**Reranking also wins semantic queries** (0.565 vs dense's 0.449), which
reverses what 13 queries said. See [What went wrong](#what-went-wrong).

**Hybrid is the weakest link in the chain, and still earns its place.** It beats
dense overall only marginally (0.570 vs 0.563) and is *worse* than dense on
semantic queries (0.384 vs 0.449) — RRF dilutes a confident single-arm answer.
But it has the best coverage of the three unreranked arms (recall@10 0.820), and
coverage is exactly what a reranker needs, since it cannot promote a chunk that
was never retrieved. Hybrid's job is to fill the pool; the reranker's is to
order it.

**Only one query is lost by reranking.** Across 50 queries there is a single
case where `reranked` misses something another arm found — the Jailer's Daughter
scene in *The Two Noble Kinsmen*, which all three unreranked arms place at rank
3. Set against 11 additional rank-1 answers, that is a good trade.

**Four queries defeat everything**, all semantic and all long descriptive
paraphrases sharing almost no vocabulary with their scene — for example *"a
powerful official tells a novice that nobody will believe her if she accuses him
of demanding sex"* (*Measure for Measure* II.iv). These are the honest ceiling
of the current design.

**Latency spans two orders of magnitude.** BM25 16 ms; dense and hybrid ~290 ms
(a Bedrock round trip to embed the query); reranked ~763 ms (that round trip
plus a 20-document cross-encoder pass). If a system needed sub-100 ms, BM25 is
the only option here — and on lexical queries it is genuinely good.

### Two changes measured rather than assumed

Both were hypotheses tested with the harness:

| change | result |
|---|---|
| **rerank 20 candidates, not 50** | *Identical* metrics on every measure, latency −32 %, cost −60 %. |
| **prefix play/act/scene before reranking** | Fixed a specific failure: reranking *"the two brothers argue about the inheritance"* had preferred a *Julius Caesar* scene containing *"Your brother too must die"* over the correct *As You Like It* scene. A bare mid-scene chunk gives a cross-encoder no idea which play it is from. |

---

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups
```

Copy the example environment file and edit as needed:

```bash
cp .env.example .env
```

`.env` is gitignored. **AWS credentials are never read from it** — `boto3`'s
standard chain is used (`aws configure`, SSO, instance role, or `AWS_*`
variables), so this repository never handles a secret directly.

Build the free parts of the index and search them:

```bash
uv run scriptrag ingest          # 44 works, cached locally
uv run scriptrag chunk           # 2,067 chunks + parse statistics
uv run scriptrag index           # BM25 only — costs nothing
uv run scriptrag search "the quality of mercy" --using bm25
```

Everything above runs offline. The dense and reranked paths call Bedrock:

```bash
uv run scriptrag index --dense --dry-run   # chunk count, token estimate, cost
uv run scriptrag index --dense             # ~$0.15, spends real money
uv run scriptrag eval -C bm25 -C dense -C hybrid -C reranked
```

`index --dense` is the only command that can spend a meaningful amount, and it
refuses to start without a confirmed corpus fingerprint.

---

## The corpus

```
Source/
  ProjectGutenberg-completeworksShakespeare2026.txt   the original container (5.6 MB)
  works/
    00-the-sonnets.txt                                one file per work
    07-the-tragedy-of-hamlet-prince-of-denmark.txt
    ...                                               44 in total
    manifest.json                                     provenance for each one
```

Both are committed. `Source/` holds Project Gutenberg eBook #100, *The Complete
Works of William Shakespeare* — a single file containing all 44 works.
`Source/works/` is that file split up, regenerated with:

```bash
uv run scriptrag export-works
```

**The pipeline reads `Source/works/`, not `Source/`.** The split directory is
the default corpus because one object per work is the layout this takes in S3 —
running against it exercises the same code path production will. Splitting the
container remains supported and tested; it simply no-ops on single-work files.

`Source/` is read **non-recursively** by the export command, so it cannot pick
up its own output as additional source files. If you point
`SCRIPTRAG_SOURCE__LOCAL_DIR` at a directory containing both a container and its
split output, set `SCRIPTRAG_SOURCE__RECURSIVE=false` or you will ingest
everything twice.

Set `SCRIPTRAG_SOURCE__KIND=s3` plus `SCRIPTRAG_SOURCE__S3_BUCKET` to read from
S3 instead. Both backends go through the same `DocumentSource` interface;
nothing downstream knows which is in use.

---

## Commands

A [`justfile`](justfile) wraps the common ones. Install the runner with
`uv tool install rust-just`, or ignore it and use the `uv run` equivalents:

| Task | `just` | direct |
|---|---|---|
| Install deps | `just install` | `uv sync --all-groups` |
| Tests | `just test` | `uv run pytest` |
| Types | `just typecheck` | `uv run mypy` |
| Lint | `just lint` | `uv run ruff check src tests` |
| All checks | `just check` | — |
| Show config | `just config` | `uv run scriptrag config` |
| Ingest corpus | `just ingest` | `uv run scriptrag ingest` |
| Re-split container | `just export-works` | `uv run scriptrag export-works` |
| Chunk + parse stats | `just chunk` | `uv run scriptrag chunk` |
| Build indexes | `just index` | `uv run scriptrag index` |
| Search | `just search "..."` | `uv run scriptrag search "..." --using hybrid` |
| Golden set | `just golden add "..."` | `uv run scriptrag golden add "..."` |
| Check golden set | `just golden validate` | `uv run scriptrag golden validate` |
| Import external queries | — | `uv run scriptrag golden import <file.jsonl>` |
| Evaluate | `just eval` | `uv run scriptrag eval` |
| Chat front end | — | `uv run scriptrag serve` |
| Cost of embedding | `just index-dry-run` | `uv run scriptrag index --dense --dry-run` |
| Build vectors (**costs money**) | `just index-dense` | `uv run scriptrag index --dense` |
| Clear cache | `just cache-clear` | `uv run scriptrag cache-clear` |

Useful `ingest` flags: `--limit N`, `--refresh` (ignore cache hits),
`--no-cache`, `--json`.

Every tunable value in the system lives in one file,
[`src/scriptrag/config.py`](src/scriptrag/config.py), and every one can be
overridden by an environment variable (`SCRIPTRAG_<SECTION>__<FIELD>`).
`scriptrag config` prints the resolved values.

---

## How it fits together

```mermaid
flowchart LR
    S["Source/<br/>Gutenberg container"] -->|split by TOC| W["Source/works/<br/>44 works"]
    W -->|ingest| D["RawDocument<br/>per work"]
    D -->|parse acts, scenes,<br/>speaker turns| C["2,067 chunks<br/>chunks.jsonl"]

    C --> B["BM25 index"]
    C -->|Cohere Embed<br/>on Bedrock| V["LanceDB<br/>1536-d vectors"]

    B --> R1["bm25"]
    V --> R2["dense"]
    R1 --> R3["hybrid<br/>RRF"]
    R2 --> R3
    R3 -->|Cohere Rerank<br/>on Bedrock| R4["reranked"]

    R1 & R2 & R3 & R4 --> E["eval harness<br/>golden set + metrics"]
    E --> O["results.md<br/>per_query.json"]
```

Every arm implements one `Retriever` protocol and shares one validated metadata
filter, which is what makes the comparison fair: the only thing differing
between configurations is the scoring.

---

## Architecture

```
src/scriptrag/
  config.py        every tunable value in the system, one file
  logging.py       structlog setup + `log_duration` timing helper
  models.py        domain objects, free of I/O and of boto3/lancedb
  bedrock.py       shared Bedrock client + retry policy (embed and rerank)
  cli.py           typer entry points — thin, no logic
  ingest/
    sources.py     DocumentSource protocol; local-dir and S3 backends
    cache.py       content-addressed disk cache, atomic writes
    cleaning.py    binary sniff, decoding, Gutenberg boilerplate removal
    works.py       splits a multi-work container into one document per work
    export.py      writes split works back to disk, one file per work
    service.py     orchestration; per-file failures never abort the batch
  chunk/
    parser.py      acts, scenes, speaker turns; declines rather than guesses
    chunker.py     scenes -> chunks, split on speaker turns within a budget
  index/
    tokenize.py    the analysis chain, shared by indexing and querying
    store.py       chunks.jsonl + fingerprint: the canonical chunk record
    bm25.py        fitted BM25 model, its row order, and its term sets
    service.py     ingest -> chunk -> index, idempotent on a fingerprint
    embed.py       Cohere Embed on Bedrock: batching, backoff, validation
    vectorstore.py VectorStore interface + LanceDB implementation
  retrieve/
    base.py        Retriever protocol, Result, validated metadata filters
    bm25.py        BM25Retriever
    dense.py       DenseRetriever
    fusion.py      reciprocal rank fusion
    hybrid.py      HybridRetriever
    rerank.py      Cohere Rerank on Bedrock + RerankedRetriever
    registry.py    build configurations by name
  eval/
    metrics.py     recall, success, MRR, nDCG, percentiles — pure functions
    golden.py      the JSONL golden set, and validation against the index
    builder.py     selection parsing for the golden-set builder
    importer.py    resolve externally-written queries to chunk ids
    harness.py     runs every configuration on identical terms
    report.py      markdown table + raw per-query JSON
```

Each chunk carries `play`, `act`, `scene`, `characters_present`, `speaker`, and
a `char_start`/`char_end` span into its source document. That last pair is
load-bearing: chunk text is always an exact substring of the work it came from,
which is what makes a passage quotable, a golden label verifiable, and a parser
bug visible.

---

## Ingestion — one document per work

**A source abstraction, not S3 everywhere.** `LocalDirectorySource` and
`S3Source` both satisfy `DocumentSource`, so the pipeline runs today against a
directory and switches to a bucket by changing one environment variable. The
boto3 client is constructed lazily, so importing the module — in a test, say —
never touches AWS.

**One document per work, not per file.** The corpus is a single container
holding 44 works, so a file-to-document mapping would give every chunk
`play="complete-works"` and a parse-coverage report reading "1 of 1 file" — true,
and useless. `works.py` splits the container so everything downstream can assume
documents == works, whatever the corpus layout. The split is driven by the
master table of contents rather than by scanning the body for headings: the TOC
states what *should* be present, so a work we fail to locate is **reported as
missing** rather than silently absorbed into its neighbour. A body scan cannot
tell "no such work" from "found everything".

**The split is materialised on disk, with a manifest.** `export-works` writes
the 44 works out as individual files plus a `manifest.json` recording, per work,
its source container, the exact character range it occupied, its SHA-256, and
the ingest settings in force — without which the checksums are unreproducible.
The text files themselves carry no provenance headers: anything prepended would
be chunked and embedded as though it were dialogue. Files are written with LF
endings so the committed corpus checksums identically on every platform.

The exported files are verified as a faithful record rather than a drifting
copy: an integration test ingests the container *and* the split directory and
asserts the two produce identical SHA-256s for all 44 works, and that the
manifest matches what is actually on disk.

**Cache invalidation by source version.** Entries are keyed by source key and
invalidated on the object's `version`: an S3 ETag, or `mtime:size` locally. An
object whose backend reports no version is treated as permanently stale, because
there is no way to prove it has not changed. Blobs and their metadata are
written as separate sidecar files via `os.replace`, which is atomic on Windows
and POSIX alike, so a crash mid-write cannot leave a half-entry that reads back
as valid. Cached bytes are checksummed on read.

**Failure is per-file, and it is reported.** A malformed, empty or unfetchable
file produces a `SkippedDocument` with a reason — never a crash, and never a
silent success. Ingestion ends with a coverage figure and a breakdown by skip
reason.

**Binary sniffing before decoding.** `latin-1` decodes *any* byte sequence
without raising, so an image accidentally dropped into the bucket would
otherwise be indexed as mojibake. A NUL byte or >10 % non-text bytes in the
leading sample marks a payload undecodable.

**Plays and poems are classified, not assumed.** Six of the 44 works — the
sonnets, *Venus and Adonis*, and the rest — have no acts, scenes or speakers.
They are detected by looking for act headings rather than by a hard-coded title
list, tagged `work_kind="poem"`, and take a fallback chunking path so they stay
retrievable without pretending to carry act or speaker metadata.

**Gutenberg boilerplate is stripped at ingest.** Roughly 20 KB of licence prose
wraps every Gutenberg file; left in, it gets chunked and embedded alongside
dialogue and becomes a confident nearest neighbour for any query about rights.
Stripping is conservative — absent or implausibly ordered markers leave the text
untouched — and is recorded per document so the effect is visible in the report.

---

## Chunking — a scene is the unit of retrieval

**A scene is a self-contained piece of action**, which is what a semantic query
is actually asking for. Only scenes over the token budget are split, always on a
speaker turn.

**A speech is never cut.** A single speech that exceeds the budget is kept whole
and counted as `oversized_speech` — one exists in the corpus. Truncating it
would be worse than an oversized chunk.

**Chunks are disjoint by default** (`overlap_turns = 0`). Overlapping text makes
it ambiguous which chunk a golden query should mark relevant, and the evaluation
matters more here than a marginal recall gain.

**Poems take a fallback path.** The six non-dramatic works are cut on stanza
boundaries and claim no act, scene or speaker metadata, rather than having
plausible-looking structure invented for them.

### Formats were measured, not assumed

Four rules that looked obvious turned out to be wrong on real text:

- *Casing does not identify front matter.* Most plays list scenes in the
  contents block as mixed-case `Scene I.`, but **1 Henry VI** switches to
  uppercase `SCENE I.` from Act II onward. A real scene heading is identified
  by what follows it — dialogue — not by how it is typeset.
- *"Contains a speaker cue" is too weak a test.* `DIANA.` is an entry in the
  **Pericles** cast list. A real scene contains at least three cues.
- *An act heading is not always adjacent to its first scene.* **Pericles** puts
  a fifty-line Gower chorus in between. Treating only scene headings as
  section-openers silently discarded ~21,600 characters of it.
- *`CHORUS.` is a character, not a section.* All thirteen occurrences are
  speaker cues. Treating the word as a heading split each chorus away from its
  act and left six-token chunks containing only a stage direction.

Three invariants are asserted over the whole corpus rather than over fixtures:
every chunk is a verbatim slice of its document, chunks within a work do not
overlap, and every play parses to exactly five acts.

---

## Indexing — one analysis chain, two indexes

**One analysis chain, shared by indexing and querying.** If the two disagreed, a
query token that can never match an indexed token would simply contribute
nothing — no error, just quietly worse retrieval. Gutenberg sets every
apostrophe as U+2019, so folding it to ASCII is load-bearing: without it,
`summer's` typed by a user never matches `summer’s` in the text.

**No stemming, no stopword removal.** Stemming would blur the very distinction
between the lexical and semantic arms that this project exists to measure, and
its behaviour on Early Modern English is not obviously right. Stopword removal
would damage short quoted phrases — *"the quality of mercy"* is four stopwords
and one content word.

**Candidacy comes from term overlap, not from the score.** `BM25Okapi` uses the
classic IDF, `log((N − n + 0.5) / (n + 0.5))`, which is *exactly zero* for a term
occurring in half the corpus. A chunk can contain every word of the query and
still score zero, so filtering on `score > 0` silently discards it — a
single-term query on a mid-frequency word would return nothing at all. The index
therefore stores per-chunk term sets, and the score only orders candidates.

**Filtering happens after scoring.** IDF depends on corpus-wide document
frequencies. Re-fitting over a filtered subset would make a term's rarity depend
on whatever filter the user typed; scoring globally and then discarding keeps it
a property of the corpus.

**Indexing is idempotent on a fingerprint** covering every chunk id, its text,
and the chunking settings. Cheap insurance for BM25, and necessary for the dense
index, where a rebuild means paying to re-embed. The fingerprint is also the
index version that every eval result quotes.

**The vector index refuses to be used half-built.** Metadata is written *before*
any spending, carrying a `complete` flag and an expected vector count, so an
interruption leaves a resumable index rather than a plausible-looking partial
one. This was a real bug, found by an actual interruption at 864 of 2,067
vectors.

**Filtering over-fetches rather than pushing a predicate into LanceDB.** The
filter semantics live in one place and are therefore identical for both arms;
expressing them a second time in LanceDB's query language risks the two drifting
and quietly making the comparison unfair. At 2,067 chunks the over-fetch is a
full scan and costs milliseconds — at real scale the predicate would need
pushing down, and would then need testing on both paths.

---

## The four retrieval configurations

All four satisfy one `Retriever` protocol, take the same validated metadata
filter, and are constructed by name from `retrieve/registry.py`.

| name | what it does |
|---|---|
| `bm25` | Word counting. Instant, literal, blind to anything not typed. |
| `dense` | Cohere Embed v4 vectors in LanceDB. Understands paraphrase; imprecise about exact wording. |
| `hybrid` | Both, fused by rank. Best coverage of the three. |
| `reranked` | Hybrid, then re-read by Cohere Rerank v3.5. Slowest, most accurate. |

### Reciprocal rank fusion

**RRF fuses ranks, not scores.** BM25 returns unbounded scores around 0–40 here;
dense returns cosine similarities in `[0, 1]`. Combining those directly means
normalising, and every normalisation is a decision with no obviously right
answer — min-max is dominated by whichever arm produced an outlier, z-scores
assume a distribution neither arm has, and both shift depending on how many
candidates you happened to fetch. Ranks sidestep all of it.

**`k = 60` deliberately flattens the top.** A chunk's contribution is
`1 / (k + rank)`, so rank 1 gives 1/61 and rank 2 gives 1/62 — within 2 %. That
is what makes agreement between arms beat enthusiasm from one. A small `k` would
make fusion a near-copy of whichever arm ranked first; the tests pin this by
showing the winner flips between `k = 0.5` and `k = 60`.

**Each arm is searched to `fusion_candidate_k` (50), not `k`.** A chunk BM25
ranks 2nd and dense ranks 30th cannot surface if each arm is only asked for ten.
That depth is the main knob separating hybrid from an expensive BM25.

**Filters go to each arm, not after fusion.** Filtering afterwards would let
non-matching chunks occupy candidate slots and silently shrink the pool.

**One arm failing fails the search.** A hybrid that quietly degrades to BM25
when Bedrock is unavailable would return results labelled `hybrid` that are
nothing of the sort — and in an evaluation a plausible wrong number is worse
than an error.

**Every result records its component ranks** (`(("bm25", 3), ("dense", 1))`),
because "only one arm found this" is the single most useful thing to know when a
fused result looks wrong.

### Reranking

A reranker is a cross-encoder: it reads the query and one passage *together* and
scores their relevance directly, where BM25 and the dense arm each encode the
two separately and compare. That is far more accurate and far more expensive,
which is why it runs over tens of candidates rather than thousands.

**A reranker cannot recover a chunk that was never retrieved.** Its ceiling is
whatever its candidate pool contains, which is why it *wraps* a retriever rather
than replacing one, and why the arm it wraps by default is hybrid — the one with
the best coverage.

**The reranker's score replaces the retriever's and is not comparable to it.**
Cohere returns a relevance probability in `[0, 1]`; a BM25 score of 18 and a
rerank score of 0.9 mean different things and must never be mixed.

---

## The two Cohere models

Exactly two stages call a neural model, and both are Cohere on **Amazon
Bedrock** rather than Cohere's own API. Bedrock was a requirement of the brief
and earns its place: IAM instead of a second API key to store and rotate, one
region for everything, and a single retry path shared by both models.

| | `cohere.embed-v4:0` | `cohere.rerank-v3-5:0` |
|---|---|---|
| Job | text → 1,536 numbers | score one (query, passage) pair |
| Runs at | index time **and** every dense/hybrid query | query time only |
| Volume | 2,067 chunks in 22 batched calls of 96 | 50 candidates per query, 20 returned |
| Cost | ~$0.15 for the whole corpus | pennies across every eval run |
| Latency | ~280 ms per query | ~460 ms on top of hybrid |
| Config | [`IndexConfig`](src/scriptrag/config.py) | [`RetrievalConfig`](src/scriptrag/config.py) |
| Code | [`index/embed.py`](src/scriptrag/index/embed.py) | [`retrieve/rerank.py`](src/scriptrag/retrieve/rerank.py) |

**Embed v4 is asymmetric, and getting that wrong is silent.** A passage goes in
with `input_type: search_document`, a query with `search_query`. Use one for
both and everything still works — vectors return, distances compute, results
rank. They are just quietly worse, and nothing reports it. The two paths are
separate methods and the input types come from config, never from a literal at
a call site.

**v4 rather than `embed-english-v3`** because v3 rejects any text over 2,048
characters, which a scene-sized chunk regularly exceeds. The alternatives were
truncating a third of the corpus or re-chunking smaller — and re-chunking
changes every chunk id, which would orphan the golden set. Found by a paid run
failing partway through; a local per-text ceiling now catches it in `--dry-run`.

**Rerank needs `api_version: 2`** in the Bedrock request body, and its score is
a relevance probability in `[0, 1]` that *replaces* the retriever's score rather
than combining with it.

**Throttling is expected, not exceptional.** Both models go through one
`bedrock-runtime` client with exponential backoff and full jitter — without the
jitter, concurrent batches retry in lockstep and re-throttle each other.
Embedding the corpus took 31 throttle retries across 22 calls, all recovered.
Non-retryable errors (access denied, bad model id) fail immediately rather than
after six pointless backoffs.

**A short or wrong-shaped response is an error.** Silently accepting fewer
vectors than texts would misalign every vector after it with the wrong chunk — a
corruption that produces entirely normal-looking results.

**Embedding is opt-in and previewable.** `index` builds BM25; only
`index --dense` spends anything, and `--dense --dry-run` reports the chunk
count, estimated tokens and longest chunk without making a call.

Every Bedrock call is mocked in the test suite, so all 610 tests run with no
credentials, no network, and no spend.

---

## The evaluation harness

```bash
uv run scriptrag eval -C bm25 -C dense -C hybrid -C reranked
```

Writes a markdown summary and raw per-query JSON into a run directory named for
the corpus fingerprint.

**Recall and Success are both reported, and they are not the same thing.**
Recall is the fraction of the relevant set retrieved, so Recall@1 is capped at
`1/|relevant|` — a query with three right answers scores at most 0.33 however
perfect the retriever. That is the correct definition and it is kept, but it is
unreadable alone, so Success@k (1.0 if *any* relevant chunk is in the top k) is
reported beside it. Reporting only one would flatter or damn the system
depending on which.

**Metrics are pure functions with hand-worked tests.** The arithmetic of an
evaluation is the one part that must be beyond doubt, and it is only beyond
doubt if it can be checked against values computed by hand rather than against
the implementation's own output.

**One retrieval per query, sliced at every depth.** Issuing separate searches
for k=1, k=5 and k=10 would let a non-deterministic retriever disagree with
itself between depths.

**Latency is a median of repeats** (three by default), and percentiles are
nearest-rank rather than interpolated, so every figure is a value actually
observed. A single timing on a laptop is mostly noise, and one scheduler hiccup
would otherwise become the p95 of the whole run.

**A stale golden id stops the run.** A golden query pointing at a chunk that no
longer exists does not raise anything — it scores zero, for every configuration,
forever, and drags the averages down in a way that looks like a retrieval
problem rather than a bookkeeping one. `eval` validates before it runs and
refuses rather than quietly biasing the numbers.

**Provenance is recorded, not assumed.** Every result file carries the index
fingerprint, the chunking and retrieval settings, the seed, the golden path and
the platform, so any number can be traced back to what produced it. Run
directories are named for the fingerprint, so results from different corpora
cannot be confused.

**Failures are listed by name.** Averages hide the interesting cases; the report
names every query where a configuration retrieved nothing relevant, which is
what actually leads to an improvement.

---

## The golden set

[`eval/golden.jsonl`](eval/golden.jsonl) holds 50 queries: the text, the query
type, and the chunk ids that correctly answer it.

Two ways to add more, and the second is better.

### Label them yourself, interactively

```bash
uv run scriptrag golden add "a king divides his kingdom between his daughters" --type semantic
```

Candidates are drawn from **every built configuration** and merged by RRF, and
each shows which arms found it (`dense#1  hybrid#5`). That matters: labelling
from one retriever's candidates biases the set toward it, and not symmetrically
— label a semantic query from BM25's list and the right answer may never appear,
so it is never marked relevant, and then every configuration scores worse than
it should on that query.

### Have a different system write them

[`eval/GOLDEN_SET_PROMPT.md`](eval/GOLDEN_SET_PROMPT.md) is a self-contained
prompt for a system that has not seen this code or its results. It asks for
queries plus a **verbatim locator phrase** from the passage that answers each
one — because an outside author cannot know this corpus's chunk ids, but can
quote a line.

```bash
uv run scriptrag golden import their-output.jsonl --dry-run
uv run scriptrag golden import their-output.jsonl --append
```

The importer resolves each locator against the corpus and **rejects anything it
cannot verify** — a misremembered line, a paraphrase, or a phrase that turns out
to be common across the histories. It warns when the stated play disagrees with
where the phrase actually is, which usually means a misattribution. A wrong
golden label is worse than no label: it looks like a retrieval failure forever.

Matching is deliberately forgiving about two things that are the quoter's
convention rather than the author's error, because rejecting on either throws
away perfectly good queries: **apostrophes** (the corpus uses U+2019, people
type U+0027) and **line breaks** (anyone quoting two verse lines writes them as
running prose). The second cost six of the first fifty-one imported queries
before it was handled.

The current set was produced this way. Of 51 candidates, 50 verified. The one
genuine rejection was *"Some are born great, some achieve greatness"*, which
appears in two passages of *Twelfth Night* and so cannot identify a single
ground truth.

This route is better because **a benchmark written by whoever built the
retriever tends to ask the questions it can already answer.**

---

## Testing and CI

```bash
uv run pytest        # 665 tests
uv run mypy          # --strict, clean
uv run ruff check src tests
```

The suite makes **no network calls**: the S3 path is exercised with an injected
stub client and every Bedrock call is mocked the same way. So CI runs the whole
suite on Python 3.11 and 3.13 with no credentials configured, plus a real
`index` and `search` end to end. Nothing in CI can spend money.

Coverage includes the cache, the cleaning pipeline, both sources, the container
splitter, the export and its manifest, the parser, the chunker, the analysis
chain, the chunk record, the BM25 index, metadata filters, all four retrievers,
the fusion arithmetic, the metrics, the golden set, the importer, the harness,
the report, config resolution, ingestion failure handling, and the CLI's exit
codes and JSON output.

[`tests/test_corpus_integration.py`](tests/test_corpus_integration.py)
additionally runs the real corpus end to end: no table-of-contents entry goes
missing, plays and poems classify correctly, every play parses to five acts,
every chunk is a verbatim non-overlapping slice, and *"the quality of mercy"*
and *"To be, or not to be"* each land in exactly one chunk of the right play —
the two queries from the brief, checked before the eval depends on them. It also
carries named regression tests for the three parser bugs found during chunking.
Skips itself if `Source/` is absent.

### The tests were not what caught the bugs

**Nine of the twelve recorded defects produced no error at all.** They produced
plausible, normal-looking output that was wrong — the characteristic failure of
a retrieval system, where there is no exception to catch and the output is a
ranked list that looks exactly like a correct ranked list.

What caught them was measuring something whose expected value was known
*independently of the code*:

| the measure | the bug it caught |
|---|---|
| text coverage per work (expect ~97 %, saw 80 %) | 35,500 characters of dialogue silently dropped |
| acts per play (expect 5, saw 9) | container mis-split handing one play's text to another |
| chunk-length distribution (saw a 2-token chunk) | `CHORUS.` parsed as a section heading |
| a fixture with a term in exactly half the corpus | BM25 zero-IDF discarding legitimate matches |
| verified count on a real external import (43 of 51) | a validation gate rejecting *correct* input |
| the same eval on 50 queries instead of 13 | a recommendation already given twice, reversed |

None of those are unit tests. They are **sanity metrics with a known answer**,
and every one found something a fully passing test suite had not.

---

## What went wrong

[ENGINEERING_LOG.md](ENGINEERING_LOG.md) records all twelve defects: how each
surfaced, what it cost, and what changed as a result. The one worth reading
first is entry 11.

With 13 golden queries, dense led reranking on semantic queries 0.667 to 0.550,
and I recommended — twice, in writing — routing by query type: lexical to the
reranker, semantic to the dense arm. With 50 queries, reranked leads 0.565 to
0.449. **The ordering reverses, and routing would now make the system worse.**

Nothing in the code changed between those two tables; the harness was correct
both times. What changed is that six semantic queries became twenty-six, and six
is not enough to order two configurations separated by a tenth of a point.

The result was never a bug, and it was labelled every time it was quoted — *not
strong enough to tune on*. Then a concrete recommendation was made from it
anyway, and propagated into a summary, a README, and a suggested next step.
**Stating a caveat is not the same as acting on it.** If a sample cannot support
a conclusion, the honest output is "I cannot tell yet", not a conclusion with a
footnote.

That is the strongest argument this project makes for building the harness
first, and it only exists because the harness was built first.

---

## What I would do next

**Route nothing; the reranker wins both categories.** The remaining work, in
order of likely value:

1. **Cache query embeddings.** Dense and hybrid are ~290 ms of almost entirely
   one Bedrock round trip.
2. **Sweep the chunk-size budget.** Fixed at 800 tokens throughout and never
   varied. It changes every chunk id, but the locator format makes re-importing
   the golden set cheap: locators are text and survive re-chunking.
3. **Look at the four total failures.** All semantic, all long paraphrases.
   Query expansion is explicitly out of scope here, but the ceiling they mark is
   real.

Deliberately out of scope, as set by the brief: agents and tool-calling, a web
UI or API server, query rewriting and HyDE, multi-hop retrieval, and fine-tuning.

---

## The chat front end

> On the `feature/chat-ui` branch. A web UI was **explicitly out of scope** in
> the original brief; this was added afterwards as a separate concern. Nothing
> under `src/scriptrag/serve/` is imported by the indexing, retrieval or
> evaluation paths, so the measured system is unchanged by its presence.

```bash
uv sync --all-groups
uv run scriptrag serve            # http://127.0.0.1:8000
```

Describe a scene or quote a line; it returns **the whole scene, sonnet or poem**,
verbatim, with attribution.

### What it adds, and what it deliberately does not

**Nothing is generated.** No model writes prose here. Every line returned is a
verbatim slice of the corpus with its work, act and scene attached. On a corpus
where the exact words are the point, a fluent paraphrase is the worst possible
failure: confident, plausible, and undetectable by the reader.

**Retrieval returns chunks; readers want passages.** A chunk is the unit an
index can score. [`passage.py`](src/scriptrag/passage.py) reassembles the whole
unit around it, exploiting the invariant asserted at chunking time — chunk text
is a verbatim slice of its document, with recorded offsets — so the passage is
re-sliced from the source rather than stitched from chunk texts. Anything the
chunker skipped between two parts is therefore restored rather than lost twice.

The corpus contains four shapes, and each is handled as itself:

| shape | unit returned | why |
|---|---|---|
| play scene | every chunk sharing `(doc_id, act, scene)`, re-sliced | the unit a reader asks for |
| sonnet | one numbered sonnet | `THE SONNETS` is one document holding 154 poems |
| short poem | the whole work | *The Phoenix and the Turtle* is 2,000 characters |
| long poem | the matched chunk, flagged `complete: false` | *Venus and Adonis* has no unit smaller than the work |

**One chunk can belong to several passages.** A chunk of the sonnets covers four
or five whole poems, so the chunk id alone cannot say which was meant. The query
text disambiguates, falling back to the section the chunk opens in. Getting this
wrong is invisible: it returns a real sonnet, correctly typeset and correctly
attributed, that simply is not the one asked for.

**The query is classified, and the classification does not choose the
retriever.** [`serve/reading.py`](src/scriptrag/serve/reading.py) reads a
question as lexical or semantic from shallow, inspectable signals — a quoted
phrase, an opening like *"the line about"*, a narrative verb, or Early Modern
forms like *thee* and *hath*, which are the single most reliable lexical signal
on this corpus. The reading is **shown to the reader with its reasons**, so it
can be argued with.

It is not allowed to route. Routing by query type is exactly the recommendation
that 50 golden queries reversed, and a UI that re-introduced it would make the
system worse while looking cleverer. The answer always comes from the
best-measured configuration available — `reranked`, falling back through
`hybrid`, `dense`, `bm25` when an index or Bedrock is absent.

### The interface

Alongside the passage it shows the attribution, who is on stage, the location,
and — behind a disclosure — the configuration used, the elapsed time, the chunk
id, the character offsets, and which arms found it and at what rank. Speaker
cues and stage directions are styled as a printed playtext sets them, and query
terms are highlighted, but the characters are never altered.

### API

| route | purpose |
|---|---|
| `POST /api/ask` | `{query, configuration?, alternatives?, filters?}` → answer, alternatives, neighbouring passages |
| `GET /api/passage/{chunk_id}?query=` | expand one chunk on demand |
| `GET /api/health` | chunk count, works, fingerprint, which configurations are available |
| `GET /api/works` | every work title |
| `GET /api/docs` | generated OpenAPI documentation |

`serve` binds to localhost by default. It exposes the whole corpus, and on the
dense and reranked paths it spends money per query; neither belongs on a public
interface without thought.

### A failure this surfaced

Building the demo turned up something the golden set does not cover. The brief's
own flagship semantic example — *"the scene where the two brothers argue about
the inheritance"* — returns the wrong scene:

| configuration | rank 1 |
|---|---|
| dense | **As You Like It, I.i** — correct |
| bm25 | 1 Henry VI, II.v |
| hybrid | 1 Henry VI, II.v |
| reranked | Julius Caesar, IV.i |

Dense finds it. RRF then dilutes that confident single-arm answer with BM25's
confident wrong ones, so the correct scene is not in hybrid's candidate pool at
all — and the reranker, which wraps hybrid, **cannot promote a chunk it was
never handed**. Both of those are behaviours this README already documents; what
is new is seeing them combine on the project's own headline example.

It is invisible to the harness because that query is not in the 50-query golden
set. The fix is not to re-tune on one query — that is precisely the mistake
recorded as entry 11 — but to add it to the golden set and re-measure. Until
that happens it is recorded here rather than quietly left in a demo.

## The written record

| file | what it is |
|---|---|
| [docs/index.html](docs/index.html) | a single self-contained page covering the concepts, architecture, choices, results and validation |
| [progress.md](progress.md) | chronological record of what was built at each checkpoint |
| [ENGINEERING_LOG.md](ENGINEERING_LOG.md) | what went wrong, how each defect surfaced, what it cost |
| [eval/GOLDEN_SET_PROMPT.md](eval/GOLDEN_SET_PROMPT.md) | the self-contained prompt used to have another system author the golden set |

---

## Corpus provenance and licence

The corpus is [Project Gutenberg eBook #100](https://www.gutenberg.org/ebooks/100),
*The Complete Works of William Shakespeare*, which is in the public domain in
the United States and most of the world. Gutenberg's own licence header and
footer are stripped at ingest and are not part of the indexed text; the
unmodified container is committed under `Source/` so the split is reproducible.

The code in this repository carries no licence file yet, so default copyright
applies. Add one before treating it as reusable.
