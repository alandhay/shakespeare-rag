# scriptrag

[![CI](https://github.com/alandhay/scriptrag/actions/workflows/ci.yml/badge.svg)](https://github.com/alandhay/scriptrag/actions/workflows/ci.yml)

Retrieval over a corpus of theatrical scripts (public-domain plays as unstructured
text), built to answer two different kinds of question with two different
strategies — and, more importantly, to **measure** which one actually wins:

| Query class | Example | Expected winner |
|---|---|---|
| Semantic | *"the scene where the two brothers argue about the inheritance"* | dense |
| Lexical  | *"the line about the quality of mercy"* | BM25 |

The evaluation harness is the primary deliverable. Four retrieval
configurations (BM25, dense, hybrid RRF, reranked) are built so they can be
compared on the same golden set, with Recall@k, MRR, nDCG@10 and latency
percentiles broken down by query type.

No LangChain, no LlamaIndex. The retrieval path is hand-rolled end to end.

## Status

Built in reviewable steps. Current position:

- [x] **1. Skeleton, config, ingestion, local cache**
- [x] **2. Chunker (act/scene/speaker parsing) + parse statistics**
- [x] **3. BM25 index and retriever, end-to-end CLI search**
- [x] **4. Eval harness and golden-set builder CLI**
- [x] **5. Dense retrieval via Cohere Embed on Bedrock**
- [x] **6. Hybrid fusion (RRF)**
- [x] **7. Reranking via Cohere Rerank on Bedrock**
- [x] **8. Final comparison across all four configurations**

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups
```

Then copy the example environment file and edit as needed:

```bash
cp .env.example .env
```

`.env` is gitignored. **AWS credentials are never read from it** — `boto3`'s
standard chain is used (`aws configure`, SSO, instance role, or `AWS_*`
variables), so this repository never handles a secret directly.

### The corpus

```
Source/
  ProjectGutenberg-completeworksShakespeare2026.txt   the original container (5.6MB)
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
| Cost of embedding | `just index-dry-run` | `uv run scriptrag index --dense --dry-run` |
| Build vectors (**costs money**) | `just index-dense` | `uv run scriptrag index --dense` |
| Clear cache | `just cache-clear` | `uv run scriptrag cache-clear` |

Useful `ingest` flags: `--limit N`, `--refresh` (ignore cache hits),
`--no-cache`, `--json`.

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
characters, which a scene-sized chunk regularly exceeds. Found by a paid run
failing partway through; a local per-text ceiling now catches it in `--dry-run`.

**Rerank needs `api_version: 2`** in the Bedrock request body, and its score is
a relevance probability in `[0, 1]` that *replaces* the retriever's score rather
than combining with it. A BM25 score of 18 and a rerank score of 0.9 mean
different things and must never be mixed.

**Throttling is expected, not exceptional.** Both models go through one
`bedrock-runtime` client with exponential backoff and full jitter — without the
jitter, concurrent batches retry in lockstep and re-throttle each other.
Embedding the corpus took 31 throttle retries across 22 calls, all recovered.

Every Bedrock call is mocked in the test suite, so all 610 tests run with no
credentials, no network, and no spend.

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
    metrics.py     recall, success, MRR, nDCG, percentiles -- pure functions
    golden.py      the JSONL golden set, and validation against the index
    builder.py     selection parsing for the golden-set builder
    importer.py    resolve externally-written queries to chunk ids
    harness.py     runs every configuration on identical terms
    report.py      markdown table + raw per-query JSON
```

### Design notes for step 1

**A source abstraction, not S3 everywhere.** `LocalDirectorySource` and
`S3Source` both satisfy `DocumentSource`, so the pipeline runs today against a
directory and switches to a bucket by changing one environment variable. The
boto3 client is constructed lazily, so importing the module — in a test, say —
never touches AWS.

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
otherwise be indexed as mojibake. A NUL byte or >10% non-text bytes in the
leading sample marks a payload undecodable.

**One document per work, not per file.** The corpus is a single container
holding 44 works, so a file-to-document mapping would give every chunk
`play="complete-works"` and a parse-coverage report reading "1 of 1 file" — true,
and useless. `works.py` splits the container so everything downstream can assume
documents == works, whatever the corpus layout. The split is driven by the
master table of contents rather than by scanning the body for headings: the TOC
states what *should* be present, so a work we fail to locate is **reported as
missing** rather than silently absorbed into its neighbour. A body-scan cannot
tell "no such work" from "found everything". Single-work files pass through
untouched, which is the shape the corpus takes once it is per-play objects in S3.

**The split is materialised on disk, with a manifest.** `export-works` writes
the 44 works out as individual files plus a `manifest.json` recording, per work,
its source container, the exact character range it occupied, its SHA-256, and
the ingest settings in force — without which the checksums are unreproducible.
The text files themselves carry no provenance headers: anything prepended would
be chunked and embedded as though it were dialogue. Files are written with LF
endings so the committed corpus checksums identically on every platform.

The exported files are verified as a faithful record, not a drifting copy: an
integration test ingests the container *and* the split directory and asserts the
two produce identical SHA-256s for all 44 works, and that the manifest matches
what is actually on disk.

**A single-work file takes its title from its own heading.** Reading
`07-the-tragedy-of-hamlet-prince-of-denmark.txt` must not put that string into
the `play` metadata of every chunk, so the work's own uppercase heading line is
preferred and the filename is only a fallback.

**Plays and poems are classified, not assumed.** Six of the 44 works — the
sonnets, *Venus and Adonis*, and the rest — have no acts, scenes or speakers.
They are detected by looking for act headings rather than by a hard-coded title
list, tagged `work_kind="poem"`, and will take a fallback chunking path so they
stay retrievable without pretending to carry act or speaker metadata.

**Gutenberg boilerplate is stripped at ingest.** Roughly 20KB of licence prose
wraps every Gutenberg file; left in, it gets chunked and embedded alongside
dialogue and becomes a confident nearest neighbour for any query about rights.
Stripping is conservative — absent or implausibly ordered markers leave the text
untouched — and is recorded per document so the effect is visible in the report.

### Step 1 results

`uv run scriptrag ingest` against the committed corpus:

| | |
|---|---|
| files listed / ingested | 1 / 1 |
| containers split | 1 |
| works ingested | **44** (38 plays, 6 poems) |
| skipped | 0 |
| file coverage | 100% |
| work coverage | 100% (44 of 44 TOC entries located) |

Re-ingesting the exported `Source/works/` gives the same 44 works with byte-identical
checksums and zero container splits.

The six works classified as poems are exactly the canonical non-dramatic set:
*The Sonnets*, *A Lover's Complaint*, *The Passionate Pilgrim*, *The Phoenix and
the Turtle*, *The Rape of Lucrece*, *Venus and Adonis*. The 38 plays are the 36
of the First Folio plus *Pericles* and *The Two Noble Kinsmen*.

### Step 2 results

`uv run scriptrag chunk`:

| | |
|---|---|
| works parsed | **44 / 44** (100%) |
| chunks | **2,067** — 284 whole scenes, 1,689 scene parts, 93 poem parts, 1 oversized speech |
| acts / scenes | 191 / 785 |
| speeches | 31,696 |
| distinct speakers | 1,382 |
| scenes split on speaker turns | 506 |
| tokens per chunk (budget 800) | mean 637, min 61, max 894 |
| text coverage | ≥97.5% per work; the remainder is front matter |

Every play reports exactly five acts (six for *The Taming of the Shrew*, which
has an Induction). Three invariants are asserted over the whole corpus: every
chunk is a **verbatim slice** of its document, chunks never **overlap**, and no
chunk begins **mid-speech**.

### Design notes for step 2

**Formats were measured, not assumed.** Four rules that looked obvious turned
out to be wrong on real text:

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

**A scene is the unit of retrieval.** It is a self-contained piece of action,
which is what a semantic query is actually asking for. Only scenes over the
token budget are split, always on a speaker turn.

**A speech is never cut.** A single speech that exceeds the budget is kept
whole and counted as `oversized_speech` — one exists in the corpus. Truncating
it would be worse than an oversized chunk.

**Poems take a fallback path.** The six non-dramatic works are cut on stanza
boundaries and claim no act, scene or speaker metadata, rather than having
plausible-looking structure invented for them.

**Chunks are disjoint by default** (`overlap_turns = 0`). Overlapping text makes
it ambiguous which chunk a golden query should mark relevant, and the evaluation
matters more here than a marginal recall gain.

### Step 3 results

```bash
uv run scriptrag index
uv run scriptrag search "the line about the quality of mercy"
```

2,067 chunks indexed; the BM25 build takes about a second. Re-running `index` is
a no-op unless the corpus fingerprint changed, and `--force` overrides that.

Searching is filterable end to end:

```bash
uv run scriptrag search "madness and grief" --play Hamlet -c Ophelia
uv run scriptrag search "banishment" --act IV --work-kind play
```

**How BM25 actually does**, measured rather than assumed — rank of the true
source chunk among 2,067:

| query | rank |
|---|---|
| *the quality of mercy is not strained* | **1** |
| *a horse a horse my kingdom for a horse* | **1** |
| *friends romans countrymen lend me your ears* | **1** |
| *all the world's a stage* | 2 |
| *if music be the food of love* | 6 |
| *to be or not to be that is the question* | 10 |
| *the scene where the two brothers argue about the inheritance* (semantic) | **103** |

Three of six exact phrases at rank 1 and all six within the top ten — respectable,
but BM25 is a bag of words with no phrase awareness, and length normalisation
penalises exactly the long scene chunks that contain the famous speeches. The
semantic query lands its correct answer (*As You Like It* I.i, Orlando and Oliver
on their father's will) at **rank 103**, which is the failure the dense arm exists
to fix. Putting real numbers on both is what step 4 is for.

### Design notes for step 3

**One analysis chain, shared by indexing and querying.** If the two disagreed,
a query token that can never match an indexed token would simply contribute
nothing — no error, just quietly worse retrieval. Gutenberg sets every
apostrophe as U+2019, so folding it to ASCII is load-bearing: without it,
`summer's` typed by a user never matches `summer's` in the text.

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
and the chunking settings. Cheap insurance now, necessary in step 5 when a
rebuild means paying to re-embed. The fingerprint is also the index version that
every eval result will quote.

### Step 4 results — the evaluation harness

The harness is the deliverable, so it exists before dense retrieval does. It
runs every configuration over the same golden set, on identical terms, and
writes two artefacts per run: a markdown comparison table and a raw per-query
JSON file.

```bash
uv run scriptrag golden add "the line about the quality of mercy" --type lexical
uv run scriptrag golden validate
uv run scriptrag eval
```

A worked example golden set is committed at
[`eval/golden.example.jsonl`](eval/golden.example.jsonl) — 13 hand-labelled
queries, 7 lexical and 6 semantic. Its answers were identified from the text
itself, **not** from what BM25 returned, because labelling only what one
retriever surfaces biases the golden set towards it. Run it with:

```bash
uv run scriptrag eval --golden eval/golden.example.jsonl
```

**BM25 alone, on that set:**

| | n | recall@1 | recall@5 | recall@10 | success@10 | MRR | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| **overall** | 13 | 0.462 | 0.692 | 0.769 | 0.769 | 0.529 | 0.585 | 26.8 | 47.9 |
| **lexical** | 7 | 0.714 | 0.857 | **1.000** | **1.000** | **0.764** | **0.817** | 22.4 | 30.3 |
| **semantic** | 6 | 0.167 | 0.500 | 0.500 | 0.500 | **0.256** | **0.314** | 30.5 | 47.9 |

BM25 finds every lexical answer within ten results and puts most at rank 1. On
semantic queries it misses half of them entirely — MRR **0.764 vs 0.256**, a
threefold gap. That is the number the dense arm has to close, and it is now
measured rather than asserted.

The three semantic queries BM25 fails completely are listed by name in the
report: the brothers arguing over the inheritance, the lovers meeting at the
feast, and the prince meeting his father's ghost. None share enough vocabulary
with their answer for a bag-of-words model to find them.

### Design notes for step 4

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

**Latency is a median of repeats** (three by default). A single timing on a
laptop is mostly noise, and one scheduler hiccup would otherwise become the p95
of the whole run.

**A stale golden id stops the run.** A golden query pointing at a chunk that no
longer exists does not raise anything — it scores zero, for every
configuration, forever, and drags the averages down in a way that looks like a
retrieval problem rather than a bookkeeping one. `eval` validates before it
runs and refuses rather than quietly biasing the numbers.

**Provenance is recorded, not assumed.** Every result file carries the index
fingerprint, the chunking and retrieval settings, the seed, the golden path and
the platform, so any number can be traced back to what produced it. Run
directories are named for the fingerprint, so results from different corpora
cannot be confused.

**Failures are listed by name.** Averages hide the interesting cases; the report
names every query where a configuration retrieved nothing relevant, which is
what actually leads to an improvement.

### Step 5 results — BM25 vs dense

```bash
uv run scriptrag index --dense --dry-run   # what it would cost
uv run scriptrag index --dense             # 2,067 chunks, 22 Bedrock calls
uv run scriptrag eval --golden eval/golden.example.jsonl
```

| configuration | n | recall@1 | recall@5 | recall@10 | success@10 | MRR | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| **overall** — bm25 | 13 | 0.462 | 0.692 | 0.769 | 0.769 | 0.529 | 0.585 | 19.5 | 25.9 |
| **overall** — dense | 13 | 0.462 | 0.615 | 0.692 | 0.769 | **0.625** | **0.600** | 283.1 | 756.7 |
| **lexical** — bm25 | 7 | 0.714 | 0.857 | **1.000** | **1.000** | **0.764** | **0.817** | 16.2 | 25.9 |
| **lexical** — dense | 7 | 0.571 | 0.571 | 0.714 | 0.714 | 0.589 | 0.616 | 283.1 | 756.7 |
| **semantic** — bm25 | 6 | 0.167 | 0.500 | 0.500 | 0.500 | 0.256 | 0.314 | 19.5 | 23.6 |
| **semantic** — dense | 6 | 0.333 | **0.667** | **0.667** | **0.833** | **0.667** | **0.581** | 279.5 | 299.9 |

**Each wins its own class, and the prediction holds.** On semantic queries dense
more than doubles BM25's MRR (0.667 vs 0.256); on lexical queries BM25 is ahead
(0.764 vs 0.589) and finds every answer within ten results where dense finds
five of seven.

**The failures are complementary**, which is the whole argument for step 6.
Rank of the first correct answer:

| type | bm25 | dense | query |
|---|---|---|---|
| lexical | 1 | 1 | *a horse a horse my kingdom for a horse* |
| lexical | 1 | 8 | *friends romans countrymen lend me your ears* |
| lexical | 4 | 1 | *if music be the food of love play on* |
| lexical | **1** | **MISS** | *out damned spot* |
| lexical | 1 | 1 | *the quality of mercy* |
| lexical | 10 | **1** | *to be or not to be* |
| lexical | **1** | **MISS** | *tomorrow and tomorrow and tomorrow* |
| semantic | 3 | 1 | *a king divides his kingdom between his daughters* |
| semantic | 1 | 2 | *a moneylender demands a pound of flesh* |
| semantic | **MISS** | **1** | *a prince meets his father's ghost* |
| semantic | 5 | 2 | *a shipwrecked woman disguises herself as a man* |
| semantic | **MISS** | **1** | *the two brothers argue about the inheritance* |
| semantic | MISS | MISS | *two young lovers meet at a feast* |

BM25 misses three semantic queries outright; dense answers two of them at rank
1. Dense misses two lexical queries outright; BM25 answers both at rank 1. Only
one query defeats both.

**Latency is the trade.** Dense costs ~283ms at p50 against BM25's ~20ms,
almost entirely the Bedrock round trip to embed the query — the vector search
itself is sub-millisecond. A production system would cache query embeddings or
host the model closer.

### Design notes for step 5

**Documents and queries are embedded differently, and it matters more than it
looks.** Cohere v3/v4 embeddings are *asymmetric*: a passage goes in with
`search_document`, a query with `search_query`. Using one type for both still
returns perfectly good-looking vectors and still retrieves plausible results —
it is just measurably worse, and nothing anywhere reports it. The two paths are
separate methods and the input types come from config, so no call site can get
it wrong.

**embed-v4, not embed-english-v3 — forced by a hard limit.** Bedrock's v3
endpoint rejects any single text over **2048 characters**, and scene chunks run
to ~3,500. The alternatives were truncating a third of the corpus or
re-chunking smaller, and re-chunking changes every chunk id, which would orphan
the golden set. v4 takes the full chunk. There is now a configurable per-text
ceiling so `--dry-run` catches this class of failure locally rather than
mid-run, after earlier batches have been paid for.

**Embedding is opt-in and previewable.** `index` builds BM25; only
`index --dense` spends anything, and `--dense --dry-run` reports the chunk
count, estimated tokens and longest chunk without making a call.

**Throttling is expected, not exceptional.** Bedrock throttles Cohere embed on
burst — roughly a third of batches in practice. Retries use exponential backoff
with *full jitter*; without jitter, concurrent batches retry in lockstep and
re-throttle each other. Non-retryable errors (access denied, bad model id) fail
immediately rather than after six pointless backoffs.

**A short or wrong-shaped response is an error.** Silently accepting fewer
vectors than texts would misalign every vector after it with the wrong chunk —
a corruption that produces entirely normal-looking results.

**The vector index refuses to be used half-built.** See below; this was a real
bug, found by an actual interruption.

**Filtering over-fetches rather than pushing a predicate into LanceDB.** The
filter semantics live in one place and are therefore identical for both arms;
expressing them a second time in LanceDB's query language risks the two drifting
and quietly making the comparison unfair. At 2,067 chunks the over-fetch is a
full scan and costs milliseconds — at real scale the predicate would need
pushing down, and would then need testing on both paths.

### Step 6 results — hybrid fusion, and the trade it makes

| configuration | n | recall@10 | success@10 | MRR | nDCG@10 | p50 ms |
|---|---|---|---|---|---|---|
| **overall** — bm25 | 13 | 0.769 | 0.769 | 0.529 | 0.585 | 19 |
| **overall** — dense | 13 | 0.692 | 0.769 | **0.625** | 0.600 | 333 |
| **overall** — hybrid | 13 | **0.846** | **0.923** | 0.589 | **0.645** | 332 |

**Hybrid is not a clean win, and the shape of the loss is the interesting part.**
It takes recall@10, success@10 and nDCG@10, but *loses MRR to dense*.

Rank of the first correct answer, per query:

| type | bm25 | dense | hybrid | query |
|---|---|---|---|---|
| lexical | 1 | 1 | 1 | *a horse a horse my kingdom for a horse* |
| lexical | 1 | 8 | 2 | *friends romans countrymen* |
| lexical | 4 | 1 | 1 | *if music be the food of love* |
| lexical | **1** | MISS | **8** | *out damned spot* |
| lexical | 1 | 1 | 1 | *the quality of mercy* |
| lexical | 10 | 1 | 2 | *to be or not to be* |
| lexical | **1** | MISS | **6** | *tomorrow and tomorrow and tomorrow* |
| semantic | 3 | 1 | 1 | *a king divides his kingdom* |
| semantic | 1 | 2 | 1 | *a moneylender demands a pound of flesh* |
| semantic | MISS | **1** | **6** | *a prince meets his father's ghost* |
| semantic | 5 | 2 | 1 | *a shipwrecked woman disguises herself* |
| semantic | MISS | **1** | **5** | *the two brothers argue about the inheritance* |
| semantic | MISS | MISS | MISS | *two young lovers meet at a feast* |

| | complete misses | answers at rank 1 |
|---|---|---|
| bm25 | 3 | 6 / 13 |
| dense | 3 | 7 / 13 |
| **hybrid** | **1** | 6 / 13 |

**Fusion captures the union and dilutes the top.** Every query either arm could
answer, hybrid answers — complete misses drop from three to one. But a chunk
only *one* arm found scores roughly half of one both arms found, so those
answers land mid-pack instead of first: *out damned spot* goes 1 → 8, *the
prince meets his father's ghost* goes 1 → 6.

That is RRF working as designed, not a bug. It is also precisely the case for
step 7: **hybrid produces the best candidate pool (12 of 13 queries answered
somewhere in the top ten), and a reranker's job is to restore precision at the
top of that pool.** A reranker cannot recover a chunk that was never retrieved,
so maximising coverage first and fixing the ordering second is the right order.

**Latency:** hybrid costs about what dense costs (~332ms), because both must
embed the query. BM25's ~19ms is noise beside the Bedrock round trip. The arms
run sequentially; running them concurrently would save almost nothing, since
dense dominates.

### Design notes for step 6

**RRF fuses ranks, not scores.** BM25 returns unbounded scores around 0-40 here;
dense returns cosine similarities in `[0, 1]`. Combining those directly means
normalising, and every normalisation is a decision with no obviously right
answer — min-max is dominated by whichever arm produced an outlier, z-scores
assume a distribution neither arm has, and both shift depending on how many
candidates you happened to fetch. Ranks sidestep all of it.

**`k = 60` deliberately flattens the top.** A chunk's contribution is
`1 / (k + rank)`, so rank 1 gives 1/61 and rank 2 gives 1/62 — within 2%. That
is what makes agreement between arms beat enthusiasm from one. A small `k` would
make fusion a near-copy of whichever arm ranked first; the tests pin this by
showing the winner flips between `k=0.5` and `k=60`.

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
because "only one arm found this" is the single most useful thing to know when
a fused result looks wrong.

## Final results

```bash
uv run scriptrag eval -C bm25 -C dense -C hybrid -C reranked
```

**50 hand-labelled queries** (24 lexical, 26 semantic), written by a separate
system against [`eval/GOLDEN_SET_PROMPT.md`](eval/GOLDEN_SET_PROMPT.md) and
verified locator-by-locator against the corpus. 2,067 chunks, fingerprint
`d4cbc43cf1a53b2a`.

### Overall

| configuration | recall@1 | recall@10 | MRR | nDCG@10 | p50 ms |
|---|---|---|---|---|---|
| bm25 | 0.440 | 0.660 | 0.523 | 0.557 | **16** |
| dense | 0.460 | 0.800 | 0.563 | 0.620 | 280 |
| hybrid | 0.460 | 0.820 | 0.570 | 0.630 | 303 |
| **reranked** | **0.680** | **0.900** | **0.774** | **0.806** | 763 |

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

**Reranking also wins semantic queries** (0.565 vs dense's 0.449), and this
**reverses what 13 queries said**. On the smaller set dense led semantic 0.667
to 0.550 and I recommended routing by query type. That recommendation was
wrong: it rested on six semantic queries. See
[ENGINEERING_LOG.md](ENGINEERING_LOG.md) — it is the clearest illustration in
this project of why the golden set had to grow before anything was tuned on it.

**Hybrid is the weakest link in the chain, and still earns its place.** It only
marginally beats dense overall (0.570 vs 0.563) and is *worse* than dense on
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
of demanding sex"* (*Measure for Measure* II.iv). These are the genuinely hard
cases and the honest ceiling of the current design.

**Latency spans two orders of magnitude:** BM25 16ms, dense and hybrid ~290ms (a
Bedrock round trip to embed the query), reranked ~763ms (that round trip plus a
20-document cross-encoder pass). If a system needed sub-100ms, BM25 is the only
option here — and on lexical queries it is genuinely good (MRR 0.821).

### Two measured improvements

Both were hypotheses from an earlier run, tested with the harness rather than
assumed:

| change | result |
|---|---|
| **rerank 20 candidates, not 50** | *Identical* metrics on every measure, latency −32%, cost −60%. |
| **prefix play/act/scene before reranking** | Fixed a specific failure: reranking *"the two brothers argue about the inheritance"* had preferred a *Julius Caesar* scene containing *"Your brother too must die"* over the correct *As You Like It* scene. A bare mid-scene chunk gives a cross-encoder no idea which play it is from. |

### What I would do next

**Route nothing; the reranker wins both categories.** The obvious remaining work
is instead:

1. **Cache query embeddings.** Dense and hybrid are ~290ms of almost entirely
   one Bedrock round trip.
2. **Sweep the chunk-size budget.** Fixed at 800 tokens since step 2 and never
   varied. Note it changes every chunk id, so the golden set needs re-importing
   afterwards — which the locator format makes cheap, since locators are text
   and survive re-chunking.
3. **Look at the four total failures.** All semantic, all long paraphrases.
   Query expansion is explicitly out of scope here, but the ceiling they mark is
   real.

## Growing the golden set

Everything above rests on 13 queries. That is enough to show the shape of the
problem and not enough to separate configurations differing by a few points, so
this is the highest-value work remaining.

Two ways to add queries, and the second is better:

**Label them yourself, interactively.**

```bash
uv run scriptrag golden add "a king divides his kingdom between his daughters" --type semantic
```

Candidates are drawn from **every built configuration** and merged by RRF, and
each shows which arms found it (`dense#1  hybrid#5`). That matters: labelling
from one retriever's candidates biases the set toward it, and not symmetrically
— label a semantic query from BM25's list and the right answer may never appear,
so it is never marked relevant, and then every configuration scores worse than
it should on that query.

**Have a different system write them.** [`eval/GOLDEN_SET_PROMPT.md`](eval/GOLDEN_SET_PROMPT.md)
is a self-contained prompt for a system that has not seen this code or its
results. It asks for queries plus a **verbatim locator phrase** from the passage
that answers each one — because an outside author cannot know this corpus's
chunk ids, but can quote a line.

```bash
uv run scriptrag golden import their-output.jsonl --dry-run
uv run scriptrag golden import their-output.jsonl --append
```

The importer resolves each locator against the corpus and **rejects anything it
cannot verify** — a misremembered line, a paraphrase, or a phrase that turns out
to be common across the histories. It warns when the stated play disagrees with
where the phrase actually is, which usually means a misattribution. A wrong
golden label is worse than no label: it looks like a retrieval failure forever.

This is the better option because a benchmark written by whoever built the
retriever tends to ask the questions it can already answer.

## Testing

`uv run pytest`. The suite makes **no network calls**: the S3 path is exercised
with an injected stub client, and Bedrock will be mocked the same way. Coverage
so far is the cache, the cleaning pipeline, both sources, the container splitter,
the export and its manifest, the parser, the chunker, the analysis chain, the
chunk record, the BM25 index, metadata filters, retrieval, the metrics, the
golden set, the harness, the report, config resolution, ingestion failure
handling, and the CLI's exit codes and JSON output — **605 tests**.

`tests/test_corpus_integration.py` additionally runs the real corpus end to end:
no table-of-contents entry goes missing, plays and poems classify correctly,
every play parses to five acts, every chunk is a verbatim non-overlapping slice,
and *"the quality of mercy"* and *"To be, or not to be"* each land in exactly
one chunk of the right play — the two queries from the brief, checked before the
eval depends on them. It also carries named regression tests for the three
parser bugs found during step 2. Skips itself if `Source/` is absent.

## The written record

| file | what it is |
|---|---|
| [progress.md](progress.md) | chronological record of what was built at each checkpoint |
| [ENGINEERING_LOG.md](ENGINEERING_LOG.md) | what went wrong, how each defect surfaced, what it cost |
| [docs/index.html](docs/index.html) | a single self-contained page covering architecture, choices, results and validation |
