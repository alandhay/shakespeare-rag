# Progress log

> Companion document: [ENGINEERING_LOG.md](ENGINEERING_LOG.md) records every
> defect found during the build, how each surfaced, what it cost, and what
> changed as a result. This file is the chronological record of what was
> *built*; that one is the record of what went *wrong*, which is the more
> instructive half.

A running record of milestones: what was built, what it produced, what comes
next, and which decisions were made along the way. Updated at each checkpoint.

Build order is the eight steps from the brief. Checkpoints are review gates —
work stops there until signed off.

---

## Step 1 — Skeleton, config, S3 ingestion, local cache ✅

**Status:** complete, reviewed at checkpoint.

### What was built

| Module | Purpose |
|---|---|
| `config.py` | Every tunable in the system, one file. Includes chunk/index/retrieval/eval values not yet used, so they are reviewable now instead of appearing as literals later. |
| `logging.py` | structlog setup plus `log_duration`, the timing context manager every retrieval call will use. |
| `models.py` | Domain objects (`SourceObject`, `RawDocument`, `IngestReport`). No I/O, no boto3, no lancedb — every layer can import them freely. |
| `cli.py` | typer entry points. Thin: resolve config, call a service, render. No logic. |
| `ingest/sources.py` | `DocumentSource` protocol with local-directory and S3 backends. boto3 client is lazy, so importing never touches AWS. |
| `ingest/cache.py` | Content-addressed disk cache, atomic writes, checksum on read. |
| `ingest/cleaning.py` | Binary sniff → decode → Gutenberg boilerplate removal → whitespace normalisation. |
| `ingest/works.py` | Splits a multi-work container file into one document per work. |
| `ingest/service.py` | Orchestration. A bad file is skipped with a recorded reason, never a crash. |

### What it produced

`uv run scriptrag ingest` against the committed corpus (Gutenberg eBook #100):

```
files listed / ingested    1 / 1
containers split           1
works ingested             44   (play=38, poem=6)
skipped                    0
file coverage              100.0%
work coverage              100.0%   (44 of 44 TOC entries located)
```

> **Corrected during step 2.** One of those 44 was located at the wrong
> offset. See *The container mis-split* under step 2 — `located` is not the
> same as `correctly located`, and this figure did not distinguish them.

The 6 poems are exactly the canonical non-dramatic set (Sonnets, *A Lover's
Complaint*, *The Passionate Pilgrim*, *The Phoenix and the Turtle*, *The Rape of
Lucrece*, *Venus and Adonis*). The 38 plays are the First Folio 36 plus
*Pericles* and *The Two Noble Kinsmen*.

**Quality gates:** ruff clean, `mypy --strict` clean, 95 tests passing, 96% line
coverage, zero network calls in the test suite.

### Decisions taken

| Decision | Reasoning |
|---|---|
| Source behind an interface, local backend first | Runs today against `Source/`; switches to S3 by changing one environment variable. Nothing downstream knows which is in use. |
| One document per **work**, not per file | The corpus is one 5.6MB container. A file-to-document mapping would give every chunk `play="complete-works"` and a coverage report reading "1 of 1 file" — true, and useless. |
| Container split driven by the table of contents | The TOC states what *should* be present, so a work we fail to find is **reported missing**. A body scan cannot tell "no such work" from "found everything". |
| Poems detected, not assumed | Classified by looking for act headings rather than a hard-coded title list. Tagged `work_kind="poem"` for a fallback chunking path in step 2. |
| Binary sniff before decoding | `latin-1` decodes any byte sequence without raising, so a stray image would be indexed as mojibake instead of skipped. |
| Cache invalidated by source version | S3 ETag, or `mtime:size` locally. No version means permanently stale, since freshness cannot be proven. |
| Boilerplate stripped at ingest | ~20KB of licence prose per Gutenberg file would otherwise be embedded and surface as a confident match for any query about rights. |
| `uv.lock` committed | This is an application, not a library; the resolved dependency set is part of the deliverable. |

### Bug found and fixed

`configure_logging` bound `sys.stderr` once at call time. Any later stream
replacement — pytest capture, typer's `CliRunner`, a caller redirecting output —
left the logger writing to a closed handle. Fixed with a late-binding proxy that
resolves `sys.stderr` per write. Surfaced while adding CLI tests; it would have
affected any redirected-output context, not just tests.

### Carried forward into step 2

Each play opens with its **own** `Contents` block listing acts and scenes in
mixed case (`Scene I. Elsinore. A platform before the Castle`) *before* the
body's uppercase `SCENE I.` headings. The chunker must skip that block or it
will emit roughly 1,200 phantom scene chunks. Body headings are `ACT I` and
`SCENE I. <location>`.

---

## Step 1a — On-disk split (`export-works`) ✅

**Status:** complete. Added after step 1 at your request, so the split is a
permanent, inspectable artefact rather than an in-memory intermediate.

### What was built

`ingest/export.py` plus a `scriptrag export-works` command. It writes the 44
works out as individual files with a manifest:

```
Source/
  ProjectGutenberg-completeworksShakespeare2026.txt   original container (5.6MB)
  works/
    00-the-sonnets.txt
    01-all-s-well-that-ends-well.txt
    07-the-tragedy-of-hamlet-prince-of-denmark.txt
    ...                                               44 files
    manifest.json
```

`manifest.json` is the actual record: per work, its source container, the exact
character range it occupied there, its SHA-256, its kind, and the ingest
settings in force at the time — without which the checksums are unreproducible.

**Verified lossless.** Ingesting the container and ingesting the split directory
produce identical SHA-256s for all 44 works. Asserted in
`tests/test_corpus_integration.py::TestRoundTrip`.

> **Note:** the round trip proves the two *paths* agree, not that the split
> boundaries are right — both paths shared the same faulty boundary until
> step 2 found it. Boundary correctness now has its own tests.

### Decisions taken

| Decision | Reasoning |
|---|---|
| Default corpus is now `Source/works/`, not `Source/` | One object per work is the layout this takes in S3. Running against it exercises the production code path. Container splitting stays supported and tested; it no-ops on single-work files. |
| Filenames are `NN-slug.txt` | The ordinal prefix preserves the container's play order, which a directory listing otherwise destroys. The filename becomes the work's identity once the corpus is per-file, and document ids end up in the golden set — so the scheme is deliberately boring and stable. |
| Text files carry no provenance headers | Anything prepended would be chunked and embedded as if it were dialogue. Provenance lives in the manifest. |
| LF line endings, forced | The corpus is committed; Windows CRLF would change every checksum. |
| Orphaned files reported, never deleted | A work removed from the container leaves a stale file behind. Saying so is this command's job; deleting the user's files is not. |
| `--input` read non-recursively | `Source/works/` sits *inside* `Source/`. Recursive reads would make a second export ingest its own output. |

### Bug caught by the round-trip

Reading the split files gave each work the title
`07-the-tragedy-of-hamlet-prince-of-denmark` — derived from the filename — which
would have become the `play` metadata on every chunk in step 2. Fixed:
`leading_title()` reads the work's own uppercase heading line, with the filename
as fallback only. This is exactly the class of error that stays invisible until
eval numbers are inexplicably poor.

### Quality gates

ruff clean, `mypy --strict` clean, **135 tests passing, 92% line coverage**, no
network calls.

---

## Step 2 — Chunker, tests, parse statistics ✅

**Status:** complete, awaiting review.

### What it produced

`uv run scriptrag chunk`:

```
works parsed                    44 / 44   (100%)
chunks                          2,067
  by kind                       scene=284, scene_part=1,689, poem_part=93,
                                oversized_speech=1
acts / scenes                   191 / 785
speeches                        31,696
distinct speakers               1,382
scenes split on speaker turns   506
tokens per chunk (budget 800)   mean 637, min 61, max 894
text coverage                   >=97.5% per work (remainder is front matter)
```

Every play reports exactly five acts — six for *The Taming of the Shrew*, which
opens with an Induction.

### What was built

| Module | Purpose |
|---|---|
| `chunk/parser.py` | Finds the play proper, then acts, scenes and speaker turns. Declines rather than guesses. |
| `chunk/chunker.py` | Turns parsed structure into chunks within a token budget. |
| `models.py` | `Chunk`, `ChunkKind`, `WorkParseResult`, `ChunkReport`. |
| `cli.py` | `scriptrag chunk` — parse statistics, per-work table, sample chunks, JSON. |

### Three invariants, asserted over the whole corpus

1. **Every chunk is a verbatim slice** of its document between `char_start` and
   `char_end`. Nothing is rewritten, joined or reflowed, so offsets can be
   trusted for citation.
2. **Chunks never overlap.**
3. **No chunk begins mid-speech.**

### Decisions taken

| Decision | Reasoning |
|---|---|
| A scene is the unit of retrieval | Self-contained action — what a semantic query actually asks for. Only over-budget scenes are split. |
| A speech is never cut | An over-budget speech is kept whole and counted as `oversized_speech` (one exists). A truncated speech is worse than an oversized chunk. |
| Poems take a fallback path | Cut on stanza boundaries, claiming no act/scene/speaker metadata rather than inventing plausible-looking structure. |
| Chunks are disjoint (`overlap_turns = 0`) | Overlapping text makes it ambiguous which chunk a golden query should mark relevant. The evaluation matters more than a marginal recall gain. |
| Runt tails merged back | Budget splitting leaves a one- or two-line fragment; too little context to retrieve, and it would pollute the eval. |
| Speech-less sections merged forward | `ACT II / Flourish. Enter Chorus.` is not an answer to any question. |
| Token estimate is a divisor, not a tokenizer | The budget only needs to be consistent; the embedding tokenizer is not available offline. Divisor lives in config for recalibration. |
| Chunk ids derived from position | `hamlet-s0007-p03` — readable for hand-written golden queries, and stable across re-runs so those queries keep working. |

### Formats measured, not assumed

Four rules that looked obvious were wrong on real text:

- **Casing does not identify front matter.** Most plays list scenes as
  mixed-case `Scene I.`, but *1 Henry VI* switches to uppercase `SCENE I.` from
  Act II. A real scene heading is identified by what follows it — dialogue.
- **"Contains a speaker cue" is too weak.** `DIANA.` is a *Pericles* cast-list
  entry. A real scene needs at least three cues.
- **An act heading is not always adjacent to its first scene.** *Pericles* puts
  a fifty-line Gower chorus in between.
- **`CHORUS.` is a character, not a section.** All thirteen occurrences are
  speaker cues.

### Bugs found and fixed during step 2

| Bug | Impact | How it surfaced |
|---|---|---|
| **Container mis-split** (see below) | Pericles absorbed 31 lines of Richard II; Richard II started mid-front-matter | Investigating an anomalous act count |
| Content under a bare act heading was discarded | ~21,600 chars of Gower's choruses and ~13,900 chars of the *Dream*'s play-within-a-play silently lost | Text-coverage metric showing 80% |
| `CHORUS` treated as a section heading | Chorus speeches split from their act; six-token orphan chunks | Inspecting the smallest chunks |

Each now has a named regression test against the real corpus.

### The container mis-split (step 1a correction)

The table of contents lists `KING RICHARD THE SECOND`. The body heading reads
`THE LIFE AND DEATH OF KING RICHARD THE SECOND`, and the **first entry of that
play's cast list** is the character `KING RICHARD THE SECOND` — an exact
whole-line match, 31 lines past the real heading. The splitter matched the cast
entry, handed the intervening title and contents block to *Pericles*, and still
reported the work as successfully located.

**The lesson: `located` is not the same as `correctly located`.** The 100%
work-coverage figure reported at the step 1 checkpoint was overstated.

Fixed by matching *headings* rather than lines: a candidate may carry an
all-caps prefix (the longer ceremonial title), and is only "strong" if a
`Contents` or `Dramatis Personae` block follows shortly after. Weak matches are
now reported. The work's title is taken from its own heading, not the
catalogue entry, so the container and per-file paths agree on identity; the TOC
name is kept in the manifest as provenance.

`Source/works/` was re-exported. One file was renamed:
`27-king-richard-the-second.txt` → `27-the-life-and-death-of-king-richard-the-second.txt`.

### Quality gates

ruff clean, `mypy --strict` clean, **224 tests passing, 94% line coverage**, no
network calls.

### Carried forward into step 3

- Chunk ids are the identity that golden queries will reference. They are stable
  under re-runs but **would move if chunking config changed**, so `max_tokens`
  should be settled before the golden set is written.
- One chunk id slug is truncated mid-word
  (`the-life-and-death-of-king-richard-the-s-...`). Cosmetic; ids remain unique
  and stable.

---

## Step 3 — BM25 index and retriever, end-to-end CLI search ✅

**Status:** complete, awaiting review.

### What it produced

```
uv run scriptrag index      ->  2,067 chunks indexed, fingerprint d4cbc43cf1a53b2a
uv run scriptrag search "the line about the quality of mercy"
                            ->  rank 1: THE MERCHANT OF VENICE, ACT IV, SCENE I
```

Rank of the true source chunk among 2,067, measured rather than assumed:

| query | rank |
|---|---|
| *the quality of mercy is not strained* | **1** |
| *a horse a horse my kingdom for a horse* | **1** |
| *friends romans countrymen lend me your ears* | **1** |
| *all the world's a stage* | 2 |
| *if music be the food of love* | 6 |
| *to be or not to be that is the question* | 10 |
| *the scene where the two brothers argue about the inheritance* (semantic) | **103** |

Three of six exact phrases at rank 1, all six in the top ten. BM25 is a bag of
words with no phrase awareness, and length normalisation penalises the long
scene chunks that hold the famous speeches. The semantic query puts its correct
answer (*As You Like It* I.i) at rank 103 — the gap the dense arm exists to close.

### What was built

| Module | Purpose |
|---|---|
| `index/tokenize.py` | The analysis chain, shared by indexing and querying. |
| `index/store.py` | `chunks.jsonl`, index metadata, and the corpus fingerprint. |
| `index/bm25.py` | Fitted BM25 model, its row order, and its per-chunk term sets. |
| `index/service.py` | ingest → chunk → index, idempotent on the fingerprint. |
| `retrieve/base.py` | `Retriever` protocol, `Result`, validated `ChunkFilter`. |
| `retrieve/bm25.py` | `BM25Retriever`. |
| `cli.py` | `scriptrag index`, `scriptrag search`. |

### Decisions taken

| Decision | Reasoning |
|---|---|
| One analysis chain for index and query | If they disagree, a query token that can never match contributes nothing — no error, just quietly worse retrieval. |
| Curly apostrophes folded to ASCII | Gutenberg sets every apostrophe as U+2019. Without folding, `summer's` typed by a user never matches the text. Load-bearing, not cosmetic. |
| No stemming | Would blur the very lexical/semantic distinction the project exists to measure, and its behaviour on Early Modern English is not obviously right. |
| No stopword removal | IDF already discounts common words, and *"the quality of mercy"* is four stopwords and one content word. |
| **Candidacy from term overlap, not score** | See the bug below. |
| Filtering after scoring | IDF depends on corpus-wide document frequencies; re-fitting on a subset would make a term's rarity depend on the user's filter. |
| Chunks kept as plain JSONL | The corpus can be grepped and diffed without loading an index — which matters when a golden query looks wrong and the question is whether the chunk or the retriever is at fault. |
| Indexing idempotent on a fingerprint | Cheap now; necessary in step 5 when a rebuild means paying to re-embed. Also the index version every eval result will quote. |
| Ties broken by `chunk_id` | Ties are common at the low end. The eval must be repeatable. |
| Unknown filter keys rejected | A silently-ignored typo would quietly invalidate an evaluation run. |

### Bug found and fixed during step 3

**`score > 0` was the wrong test for "did this chunk match?"**

`BM25Okapi` uses the classic IDF, `log((N − n + 0.5) / (n + 0.5))`, which is
**exactly zero** for a term occurring in half the corpus and negative beyond it.
A chunk can therefore contain every word of the query and still score zero. The
first implementation dropped those chunks, so a single-term query on a
mid-frequency word returned *nothing at all* — a silent, plausible-looking
failure.

Fixed by storing per-chunk term sets in the index and deciding candidacy from
term overlap, with the score used only to order candidates. Verified
like-for-like: the six exact-phrase queries above rank identically before and
after, so the change only admits chunks that were being discarded, without
disturbing the ordering of anything that already scored.

Surfaced while writing CLI tests whose small fixture corpus put a term in
exactly half the chunks — a knife-edge case that a large corpus hides.

### Quality gates

ruff clean, `mypy --strict` clean, **316 tests passing, 94% line coverage**, no
network calls.

### Carried forward into step 4

- `search` deliberately does **not** re-chunk, so it cannot detect corpus drift;
  `index` is what notices. The staleness guard protects against a mismatch
  *between the two index artefacts*, which is a different failure.
- The corpus fingerprint (`d4cbc43cf1a53b2a`) is the index version to record in
  every eval result.
- Chunk ids are stable, so golden queries written now will keep working — as
  long as the chunking config is not changed.

---

## Step 4 — Eval harness and golden-set builder ✅

**Status:** complete, awaiting review. Built **before** dense retrieval, as
specified — the measurement infrastructure comes first.

### What it produced

```bash
uv run scriptrag eval --golden eval/golden.example.jsonl
```

BM25 alone, on 13 hand-labelled queries (7 lexical, 6 semantic):

| | n | recall@1 | recall@5 | recall@10 | success@10 | MRR | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| overall | 13 | 0.462 | 0.692 | 0.769 | 0.769 | 0.529 | 0.585 | 26.8 | 47.9 |
| **lexical** | 7 | 0.714 | 0.857 | **1.000** | **1.000** | **0.764** | **0.817** | 22.4 | 30.3 |
| **semantic** | 6 | 0.167 | 0.500 | 0.500 | 0.500 | **0.256** | **0.314** | 30.5 | 47.9 |

Every lexical answer is found within ten results, most at rank 1. Half the
semantic queries are missed entirely. **MRR 0.764 vs 0.256** — a threefold gap,
now measured rather than asserted. That is the gap the dense arm has to close.

The three total semantic failures, named in the report: the brothers arguing
over the inheritance, the lovers meeting at the feast, the prince meeting his
father's ghost. None shares enough vocabulary with its answer for a
bag-of-words model to find it.

### What was built

| Module | Purpose |
|---|---|
| `eval/metrics.py` | Recall@k, Success@k, MRR, nDCG@k, percentiles. Pure functions. |
| `eval/golden.py` | The JSONL golden set: parsing, appending, and validation against the index. |
| `eval/builder.py` | Selection parsing for the builder (`1,3-5`), separated from the terminal. |
| `eval/harness.py` | Runs every configuration on identical terms; captures provenance. |
| `eval/report.py` | Markdown comparison table + raw per-query JSON. |
| `retrieve/registry.py` | Builds configurations by name; says which step the rest arrive in. |
| `cli.py` | `scriptrag eval`, `scriptrag golden add/list/validate`. |

Artefacts per run, in `eval/results/<timestamp>-<fingerprint>/`:
`results.md` (the table) and `per_query.json` (every retrieved id, rank, timing
and the full provenance). Plus `eval/results/latest.md`.

### Decisions taken

| Decision | Reasoning |
|---|---|
| **Recall *and* Success are both reported** | Recall@1 is capped at 1/\|relevant\|, so a query with three right answers scores at most 0.33 however perfect the retriever. That is the correct definition and is kept, but it is unreadable alone. Reporting only one would flatter or damn the system depending on which. |
| Metrics are pure functions, tested by hand | The arithmetic is the one part that must be beyond doubt, and it is only beyond doubt if checked against values worked out by hand rather than the implementation's own output. |
| One retrieval per query, sliced at every depth | Separate searches per k would let a non-deterministic retriever disagree with itself between depths. |
| Latency is a median of repeats (3) | A single timing on a laptop is mostly noise; one hiccup would become the p95 of the run. |
| A stale golden id **stops** the run | It scores zero for every configuration forever, and looks like a retrieval problem rather than a bookkeeping one. Refusing is the only option that does not quietly bias the numbers. |
| Provenance recorded in every result file | Index fingerprint, chunking and retrieval settings, seed, golden path, platform. Run directories are named for the fingerprint so results from different corpora cannot be confused. |
| Failing queries listed by name in the report | Averages hide the interesting cases; the named list is what leads to an improvement. |
| A query with no relevant ids is rejected | It would average a guaranteed zero into every configuration. |
| Duplicate queries rejected on append *and* on load | Two rows for one query would double-count it. |
| The example golden set was labelled from the text | Not from BM25's output. Labelling only what one retriever surfaces biases the golden set towards it — a caveat also printed in `golden add`'s help. |
| Unimplemented configurations name their step | `-C dense` says "arrives in step 5" rather than "unknown", which would leave the caller guessing whether they had made a typo. |

### Quality gates

ruff clean, `mypy --strict` clean, **446 tests passing, 95% line coverage**, no
network calls.

### Carried forward into step 5

- The golden set is yours to extend: `eval/golden.jsonl` is the default path,
  and `eval/golden.example.jsonl` is a worked demonstration, not a substitute.
- `golden add` shows BM25 candidates only. Once dense retrieval exists, the
  same queries should be labelled again from *its* candidates, or the set stays
  biased toward what BM25 can find.
- 13 queries is enough to show the shape but not to separate close
  configurations; expect the numbers to move as the set grows.

---

## Step 5 — Dense retrieval via Cohere Embed on Bedrock ✅

**Status:** complete, awaiting review. The first step that makes AWS calls and
costs money.

### What it produced

2,067 chunks embedded with `cohere.embed-v4:0` (1536d) in 22 Bedrock calls,
31 throttle retries, about six minutes. Roughly **$0.15** all in.

| configuration | n | recall@10 | success@10 | MRR | nDCG@10 | p50 ms |
|---|---|---|---|---|---|---|
| lexical — bm25 | 7 | **1.000** | **1.000** | **0.764** | **0.817** | 16 |
| lexical — dense | 7 | 0.714 | 0.714 | 0.589 | 0.616 | 283 |
| semantic — bm25 | 6 | 0.500 | 0.500 | 0.256 | 0.314 | 20 |
| semantic — dense | 6 | **0.667** | **0.833** | **0.667** | **0.581** | 280 |

Each wins its own class. On semantic queries dense more than doubles BM25's
MRR; on lexical queries BM25 finds every answer within ten results.

**The failures are complementary**, which is the case for step 6: BM25 misses
three semantic queries outright and dense answers two of them at rank 1; dense
misses two lexical queries outright and BM25 answers both at rank 1. Only one
query defeats both.

**Latency is the trade:** ~283ms p50 for dense against ~20ms for BM25, almost
entirely the Bedrock round trip to embed the query. The vector search itself is
sub-millisecond.

### What was built

| Module | Purpose |
|---|---|
| `index/embed.py` | `Embedder` protocol + `BedrockCohereEmbedder`: batching, backoff with jitter, response validation. |
| `index/vectorstore.py` | `VectorStore` interface + `LanceDBVectorStore`, and the vector-index provenance record. |
| `index/service.py` | `build_dense`: resumable, idempotent, previewable. |
| `retrieve/dense.py` | `DenseRetriever`, same protocol and filters as the BM25 arm. |
| `retrieve/registry.py` | `available_retrievers` — evaluate what is built, report what is not. |
| `cli.py` | `index --dense`, `index --dense --dry-run`, `search --using dense`. |

### Access verified before writing any code

Both models are reachable in `us-east-1` on this account:
`cohere.embed-v4:0` and `cohere.rerank-v3-5:0` (both the `invoke_model` and the
`bedrock-agent-runtime` rerank APIs work). Step 7 is de-risked.

### Decisions taken

| Decision | Reasoning |
|---|---|
| **embed-v4, not embed-english-v3** | Bedrock's v3 endpoint rejects any single text over **2048 characters**; scene chunks run to ~3,500. The alternatives were truncating a third of the corpus or re-chunking smaller — and re-chunking changes every chunk id, orphaning the golden set. |
| Documents and queries use different input types | Cohere embeddings are asymmetric. One type for both still returns good-looking vectors and plausible results; it is just measurably worse, and nothing reports it. |
| Embedding is opt-in (`--dense`) | The only step that costs money must never run by accident. |
| `--dry-run` reports before spending | Chunk count, estimated tokens, longest chunk. |
| Per-text length ceiling is configurable | So `--dry-run` catches a limit locally rather than mid-run, after earlier batches are paid for. |
| Backoff uses **full jitter** | Bedrock throttles Cohere embed on burst — about a third of batches in practice. Without jitter, concurrent batches retry in lockstep and re-throttle each other. |
| Non-retryable errors fail immediately | Access denied will fail identically six backoffs later. |
| A short response is an error | Accepting fewer vectors than texts would misalign every vector after it with the wrong chunk. |
| Vector store behind an interface | The brief asks for LanceDB and for it to be swappable; the pipeline never imports lancedb. |
| Scores are similarities in [0,1], never raw distances | So the fusion step in step 6 need not know which metric the store used. |
| Filters over-fetch rather than push down | Filter semantics stay in one place, so both arms behave identically and the comparison stays fair. At 2,067 chunks a full scan is milliseconds. |
| `eval` evaluates what is built and names what is not | Refusing to evaluate anything because one index is missing is less useful than a report that says which was skipped and why. |

### Bug found — resumability that only worked when nothing went wrong

The first corpus embedding run was killed by a 10-minute cap at 864 of 2,067
vectors. The vectors were on disk, because they are written per batch — but the
index metadata was only written *after the whole corpus finished*. So an
interrupted run left vectors with **no record of which corpus or model they
belonged to**, and the next run correctly treated the index as incompatible,
dropped everything already paid for, and started again.

Resumability that only survives a clean exit is not resumability. Fixed:

- the index is **claimed before any spending** — metadata is written up front
  with `complete: false`, so an interrupted run is recognisably resumable;
- it is rewritten with `complete: true` only when the pass finishes;
- `DenseRetriever` **refuses an incomplete index** rather than answering from a
  partly-populated one, which would silently omit part of the corpus while
  looking entirely normal;
- a run killed after the last batch but before the final write finishes its
  bookkeeping without re-embedding anything.

Nine regression tests cover this, driven by an embedder that fails mid-corpus.

The 864 vectors from the pre-fix run could not be recovered — there was no
record of what they were — so they were re-embedded. A few cents.

### Also found

Bedrock validates per-text length **before** the model sees it, so one
over-long chunk fails the whole batch with a schema error after earlier batches
have been paid for. `--dry-run` could not catch it because it makes no calls.
Now there is a local ceiling check, and the dry run reports the longest chunk.

### Quality gates

ruff clean, `mypy --strict` clean, **518 tests passing**, and still **no network
calls in the test suite** — Bedrock is stubbed with an injected fake client.

---

## Step 6 — Hybrid fusion (RRF) ✅

**Status:** complete, awaiting review. Pure code, no additional spend.

### What it produced

| configuration | recall@10 | success@10 | MRR | nDCG@10 | p50 ms |
|---|---|---|---|---|---|
| bm25 | 0.769 | 0.769 | 0.529 | 0.585 | 19 |
| dense | 0.692 | 0.769 | **0.625** | 0.600 | 333 |
| **hybrid** | **0.846** | **0.923** | 0.589 | **0.645** | 332 |

| | complete misses | answers at rank 1 |
|---|---|---|
| bm25 | 3 | 6 / 13 |
| dense | 3 | 7 / 13 |
| **hybrid** | **1** | 6 / 13 |

**Hybrid is not a clean win, and that is the useful result.** It takes
recall@10, success@10 and nDCG@10, but loses MRR to dense.

Fusion captures the union and dilutes the top. Every query either arm could
answer, hybrid answers — complete misses fall from three to one. But a chunk
only *one* arm found scores roughly half of one both arms found, so it lands
mid-pack rather than first: *out damned spot* 1 → 8, *a prince meets his
father's ghost* 1 → 6.

That is RRF working as designed. It is also the case for step 7: **hybrid gives
the best candidate pool (12 of 13 answered somewhere in the top ten), and a
reranker's job is to restore precision at the top of it.** A reranker cannot
recover a chunk that was never retrieved, so maximising coverage first and
fixing the ordering second is the right order.

### What was built

| Module | Purpose |
|---|---|
| `retrieve/fusion.py` | `reciprocal_rank_fusion` — ranks in, fused order out. No I/O, no config. |
| `retrieve/hybrid.py` | `HybridRetriever` behind the same protocol as the other arms. |
| `retrieve/base.py` | `Result.component_ranks` — which arm found this, and where. |

### Decisions taken

| Decision | Reasoning |
|---|---|
| Fuse **ranks**, not scores | BM25 gives ~0-40, dense gives [0,1]. Every normalisation is a decision with no right answer: min-max is dominated by outliers, z-scores assume a distribution neither arm has, and both shift with how many candidates were fetched. |
| `k = 60` | Flattens the top so rank 1 and rank 2 differ by under 2%, which is what makes cross-arm agreement beat single-arm enthusiasm. A small `k` makes fusion a near-copy of whichever arm ranked first — pinned by a test that flips the winner between `k=0.5` and `k=60`. |
| Arms searched to depth 50, not `k` | A chunk BM25 ranks 2nd and dense ranks 30th cannot surface if each arm is asked for ten. This is the knob separating hybrid from an expensive BM25. |
| Filters applied per arm | Filtering after fusion would let non-matching chunks occupy candidate slots and shrink the pool. |
| One arm failing fails the search | A silent degrade to BM25 would still be labelled `hybrid`; in an evaluation a plausible wrong number is worse than an error. |
| `Result.component_ranks` recorded | "Only one arm found this" is the most useful thing to know when a fused result looks wrong. |
| Arms run sequentially | Dense dominates at ~330ms; concurrency would save almost nothing. |

### Quality gates

ruff clean, `mypy --strict` clean, **547 tests passing**, no network calls in the
test suite. The fusion arithmetic is checked against hand-computed values.

---

## Steps 7 & 8 — Reranking, and the final comparison ✅

**Status:** complete. All eight steps done.

### Final table

13 golden queries (7 lexical, 6 semantic), 2,067 chunks, fingerprint
`d4cbc43cf1a53b2a`.

| configuration | recall@1 | recall@10 | success@10 | MRR | nDCG@10 | p50 ms |
|---|---|---|---|---|---|---|
| bm25 | 0.462 | 0.769 | 0.769 | 0.529 | 0.585 | **14** |
| dense | 0.462 | 0.692 | 0.769 | 0.625 | 0.600 | 314 |
| hybrid | 0.462 | **0.846** | **0.923** | 0.589 | 0.645 | 320 |
| **reranked** | **0.692** | 0.808 | 0.846 | **0.750** | **0.755** | 1166 |
| reranked-bm25 | **0.692** | 0.769 | 0.769 | 0.712 | 0.725 | 907 |

| | lexical MRR | semantic MRR |
|---|---|---|
| bm25 | 0.764 | 0.256 |
| dense | 0.589 | **0.667** |
| hybrid | 0.613 | 0.561 |
| **reranked** | **1.000** | 0.458 |
| reranked-bm25 | **1.000** | 0.375 |

### Findings

**The hypothesis held.** BM25 wins lexical, dense wins semantic, and the gap is
large in both directions.

**Reranking is transformative on lexical queries and only there.** All seven
lexical queries return at rank 1 — MRR and nDCG@10 both 1.000.

**Reranking makes semantic queries worse** (MRR 0.458 vs dense's 0.667). On
*"the two brothers argue about the inheritance"* it demotes the correct answer
— which hybrid found at rank 5 — out of the top ten, preferring a *Julius
Caesar* scene containing *"Your brother too must die"*. The cross-encoder
rewards surface overlap, which a descriptive paraphrase does not supply.

**A reranker cannot recover what was never retrieved.** `reranked` (wrapping
hybrid) answers *"a prince meets his father's ghost"* at rank 2; `reranked-bm25`
misses it, because BM25 never retrieved it. This is why the reranker wraps the
widest pool by default.

**Coverage and precision trade against each other.** Found something in the top
ten: hybrid 12/13, reranked 11/13, bm25 and dense 10/13. Answered at rank 1:
reranked 9/13, dense 7/13, bm25 and hybrid 6/13.

### What was built

| Module | Purpose |
|---|---|
| `bedrock.py` | Shared client construction and retry policy, extracted so embed and rerank cannot drift apart. |
| `retrieve/rerank.py` | `Reranker` protocol, `BedrockCohereReranker`, `RerankedRetriever`. |
| `retrieve/registry.py` | `reranked` wraps the configured arm; `reranked-<arm>` wraps any other. |

### Decisions taken

| Decision | Reasoning |
|---|---|
| The reranker **wraps** a retriever | A cross-encoder cannot recover a chunk that was never retrieved; its ceiling is the pool. |
| It wraps **hybrid** by default | Widest pool: 12 of 13 queries answered somewhere in the top ten. |
| `reranked-<arm>` also supported | Separates "the reranker helped" from "the pool was better" — and the data shows both matter. |
| Chunks reranked **verbatim** | Prefixing play/act metadata would have the reranker judging text the index never contained, making the number incomparable with the arms it is measured against. An obvious next experiment, not a free one. |
| Rerank score **replaces** the retriever's | A BM25 18 and a rerank 0.9 mean different things and must never be mixed. |
| Out-of-range response indices are an error | They would attach a score to the wrong chunk, indistinguishable from a bad ranking. |
| Retry policy extracted to `bedrock.py` | Two call sites; duplicated throttling logic means fixing throttling bugs twice. |

### Honest caveat

**Thirteen queries is too few.** Several differences above rest on one or two
queries. The golden set wants 50+, labelled from *each* retriever's candidates
rather than only BM25's, before anyone tunes on these numbers.

### Quality gates

ruff clean, `mypy --strict` clean, **578 tests passing**, no network calls in
the test suite. Total AWS spend across the whole project: well under $1.

---

## Post-build tuning round ✅

Three pieces of work after the eight steps, all driven by findings in the final
comparison rather than by guesswork.

### 1. The golden-set builder was biased, and it was my own limitation

`scriptrag golden add` drew candidates from BM25 only -- flagged in its own
docstring and never fixed. That is not a symmetric bias: label a semantic query
from BM25's candidates and the right answer may never appear at all, so it never
gets marked relevant, and then *every* configuration scores worse than it should
on that query. Labelling *"the two brothers argue about the inheritance"* would
have shown 20 candidates none of which were the answer, which BM25 ranks 103rd.

Now it draws from **every built configuration** and merges them with the same
RRF the hybrid arm uses, so the ordering a person labels against is the ordering
the system would actually produce. Each candidate shows which arms found it and
where (`dense#1  hybrid#5`), so a chunk one arm surfaced alone is visible as
such rather than looking like consensus. `--using` narrows it when wanted.

Verified live: the correct answer for that query now appears at position 3.

### 2. Rerank 20 candidates rather than 50

| | MRR | nDCG@10 | recall@10 | p50 ms |
|---|---|---|---|---|
| top_n = 50 | 0.750 | 0.755 | 0.808 | 1145 |
| **top_n = 20** | 0.750 | 0.755 | 0.808 | **827** |

Identical on every measure; 32% faster and 60% cheaper, since reranking is
priced per document. A smaller pool can only hurt recall or tie -- here it tied.
Default changed to 20.

### 3. Prefix play/act/scene before reranking

| | overall MRR | semantic MRR | semantic success@10 | lexical MRR |
|---|---|---|---|---|
| verbatim | 0.750 | 0.458 | 0.667 | 1.000 |
| **with heading** | **0.792** | **0.550** | **0.833** | 1.000 |

A direct fix for an observed failure rather than a guess. Reranking *"the two
brothers argue about the inheritance"* had preferred a *Julius Caesar* scene
containing *"Your brother too must die"* over the correct *As You Like It*
scene, dropping it out of the top ten. A bare mid-scene chunk gives a
cross-encoder no idea which play it is from. With the heading prefixed that
query goes from **missing to rank 10**, and *"a prince meets his father's
ghost"* from 2 to 1.

Cost: the reranker now judges text the index never held, so its score is a
little less comparable with the arms it is measured against. Kept in config and
documented; the sweep is one command.

### 5. An independent route for the golden set

The remaining bias is that the queries themselves were written by whoever built
the system. `eval/GOLDEN_SET_PROMPT.md` is a self-contained prompt for a system
that has not seen this code or its results.

The design problem: an outside author cannot know this corpus's chunk ids. So
the prompt asks for a **verbatim locator phrase** from the passage that answers
each query, and `scriptrag golden import` resolves locators to ids locally. The
outside system does the judgement; the tooling does the mechanical part.

That indirection doubles as the quality gate. Every locator is checked against
the corpus:

| case | outcome |
|---|---|
| resolves to exactly one passage | accepted |
| appears nowhere | **rejected** — a misremembered line or a paraphrase |
| matches several passages | **rejected** — cannot identify ground truth |
| under 12 characters | **rejected** — too short to be reliable |
| resolves, but the stated play disagrees | accepted **with a warning** — the locator is the authority, but a play mismatch usually means misattribution |

Matching normalises typographic apostrophes with the same fold the BM25 analysis
chain uses, so an author typing `strain'd` matches Gutenberg's `strain'd`.
Without that, good queries would be rejected over a typographic detail.

Verified against deliberately bad input: a misquoted line and an ambiguous
phrase were both rejected; a correctly-quoted line attributed to the wrong play
was imported with a warning naming the real play.

### 6. Work-sample polish

- GitHub Actions CI: ruff, ruff format, mypy, pytest on Python 3.11 and 3.13,
  plus an end-to-end `index` + `search`. No secrets needed -- the suite makes no
  network calls and the corpus is committed.
- `ruff format` applied across the codebase, and the check is now enforced in CI.
- Architecture diagram in the README.

### Final tuned results

| configuration | recall@1 | recall@10 | success@10 | MRR | nDCG@10 | p50 ms |
|---|---|---|---|---|---|---|
| bm25 | 0.462 | 0.769 | 0.769 | 0.529 | 0.585 | **16** |
| dense | 0.462 | 0.692 | 0.769 | 0.625 | 0.600 | 285 |
| hybrid | 0.462 | 0.654 | **0.923** | 0.589 | 0.645 | 289 |
| **reranked** | **0.731** | **0.808** | **0.923** | **0.792** | **0.783** | 793 |

**Caveat, unchanged and important:** both tuning decisions were made on 13
queries. They show the shape; they are not yet strong enough to tune on. Re-run
both sweeps as the golden set grows.

### Quality gates

ruff clean and formatted, `mypy --strict` clean, **605 tests passing**, no
network calls in the test suite. Total AWS spend across the whole project:
comfortably under $1.

---

## The golden set, grown to 50 — and a reversed conclusion ✅

The set was written by a **separate system** against
`eval/GOLDEN_SET_PROMPT.md`, which had not seen this code or its results. It
returned 51 queries with verbatim locator phrases; `scriptrag golden import`
verified them against the corpus.

**First pass: 43 of 51 verified.** Inspecting the rejections showed six were the
importer's fault — locators quoted across verse line breaks and joined with a
space, which is how anyone quotes poetry. After collapsing whitespace on both
sides: **50 of 51**. The one genuine rejection was *"Some are born great, some
achieve greatness"*, which appears in two passages of *Twelfth Night* and so
cannot identify a single ground truth.

### Results on 50 queries (24 lexical, 26 semantic)

| configuration | recall@1 | recall@10 | MRR | nDCG@10 | p50 ms |
|---|---|---|---|---|---|
| bm25 | 0.440 | 0.660 | 0.523 | 0.557 | **16** |
| dense | 0.460 | 0.800 | 0.563 | 0.620 | 280 |
| hybrid | 0.460 | 0.820 | 0.570 | 0.630 | 303 |
| **reranked** | **0.680** | **0.900** | **0.774** | **0.806** | 763 |

| | lexical MRR | semantic MRR |
|---|---|---|
| bm25 | 0.821 | 0.249 |
| dense | 0.687 | 0.449 |
| hybrid | 0.771 | 0.384 |
| **reranked** | **1.000** | **0.565** |

**The hypothesis holds** — BM25 wins lexical, dense wins semantic, by clear
margins in both directions.

**Reranking is perfect on lexical**: 24 of 24 at rank 1.

**And the 13-query conclusion is reversed.** On the small set dense led semantic
0.667 to reranked's 0.550, and I recommended routing by query type. On 50
queries reranked leads 0.565 to 0.449. Routing would now make the system worse.
Recorded as entry 11 in [ENGINEERING_LOG.md](ENGINEERING_LOG.md); it is the
clearest thing this project has to say about evaluation.

**Four queries defeat every configuration**, all semantic, all long descriptive
paraphrases sharing almost no vocabulary with their scene. That is the honest
ceiling of the current design.

---

## Remaining steps

All eight build steps are complete. Suggested next work, in order of likely
value:

| | Work | Why |
|---|---|---|
| 1 | Cache query embeddings | Dense and hybrid are ~290ms, almost entirely one Bedrock round trip. |
| 2 | ~~Route by query type~~ | **Withdrawn.** 50 queries show reranking wins both categories; routing would make the system worse. |
| 3 | Sweep the chunk-size budget | Fixed at 800 tokens since step 2 and never varied. It changes every chunk id, but the locator format makes re-importing the golden set cheap: locators are text and survive re-chunking. |
| 4 | Look at the four total failures | All semantic, all long paraphrases. They mark the honest ceiling of the current design. |
