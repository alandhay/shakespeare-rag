# Engineering log

A record of how this was actually built: what broke, how each defect surfaced,
what it cost, and what changed as a result.

[progress.md](progress.md) is the chronological record of *what was built* at
each checkpoint. This file is the record of *what went wrong* — kept separate
because the failures are the more instructive half, and because most of them
share one shape.

---

## The pattern behind nearly every defect

**Nine of the twelve entries below produced no error.** They produced plausible,
normal-looking output that was wrong. That is the characteristic failure mode of
a retrieval system: there is no exception to catch, no stack trace, and the
output is a ranked list that looks exactly like a correct ranked list.

The defence that actually worked, repeatedly, was **measuring something whose
expected value was known independently of the code**:

| the measure | the bug it caught |
|---|---|
| text coverage per work (expect ~97%, saw 80%) | 35,500 characters of dialogue silently dropped |
| acts per play (expect 5, saw 9) | container mis-split handing one play's text to another |
| chunk-length distribution (saw a 2-token chunk) | `CHORUS.` parsed as a section heading |
| a test fixture with a term in exactly half the corpus | BM25 zero-IDF discarding legitimate matches |
| verified count on a real external import (43 of 51) | a validation gate rejecting *correct* input |
| the same eval on 50 queries instead of 13 | a recommendation I had already given twice, reversed |
| like-for-like re-run after a fix | confirmed the fix changed nothing it shouldn't |

None of those were unit tests. They were **sanity metrics with a known answer**,
and every one of them found something a passing test suite had not.

---

## The defects

### 1. Logging bound `sys.stderr` at configure time

**Step 1 · found by: adding CLI tests · cost: ~20 minutes**

`configure_logging` captured `sys.stderr` once, at first call. Any later
replacement of that stream — pytest capture, typer's `CliRunner`, a caller
redirecting output — left the logger writing to a closed handle.

Surfaced as tests that passed individually and failed in a suite. That
signature almost always means shared process state, which is what it was.

*Fix:* a late-binding proxy resolving `sys.stderr` per write. Not a test-only
problem — it would have hit anything redirecting output.

---

### 2. Container mis-split: one play's text handed to another

**Step 2 · found by: an anomalous act count · cost: ~1 hour, plus an overstated
checkpoint claim**

The master table of contents lists `KING RICHARD THE SECOND`. The body heading
reads `THE LIFE AND DEATH OF KING RICHARD THE SECOND`. And the **first entry of
that play's cast list** is the character `KING RICHARD THE SECOND` — an exact
whole-line match, thirty-one lines past the real heading.

The splitter matched the cast entry. So *Pericles* absorbed Richard II's title
and contents block, Richard II began mid-front-matter, and the run reported
**44 of 44 works located, 100% coverage**.

> **The lesson, and the one I would lead with:** `located` is not the same as
> `correctly located`. My coverage metric could not tell the difference, so it
> reported success. I had presented that 100% figure at the step 1 checkpoint;
> it was wrong, and I had to correct it.

Caught only because Pericles reported 9 acts instead of 5, and I followed it up
rather than adjusting the threshold.

*Fix:* match *headings*, not lines. A candidate may carry an all-caps prefix
(the longer ceremonial title), and is "strong" only if a `Contents` or
`Dramatis Personae` block follows within ~400 characters — the signature of a
genuine work opening, which a cast-list entry does not have. Weak matches are
now reported. Regression tests reproduce the exact shape.

---

### 3. 35,500 characters of dialogue silently dropped

**Step 2 · found by: text-coverage metric · cost: ~40 minutes**

Content between an act heading and the next scene heading belonged to no
section and was discarded: every Gower chorus in *Pericles* (~21,600 chars) and
the entire play-within-a-play in *A Midsummer Night's Dream* (~13,900).

Caught because per-work text coverage read 80% where front matter alone
accounts for ~3%. Nothing else would have shown it — the chunks that *were*
produced looked perfect.

*Fix:* every heading opens a section, not only `SCENE` headings.

---

### 4. `CHORUS.` parsed as a section heading

**Step 2 · found by: inspecting the smallest chunks · cost: ~20 minutes**

All thirteen occurrences of `CHORUS` in the corpus are the speaker cue
`CHORUS.` — the Chorus of *Henry V* and *Romeo and Juliet* is a character.
Treating the word as structural split each chorus's speech from its act and
left six-token chunks containing nothing but
`ACT II\nFlourish. Enter Chorus.`

*Fix:* removed `CHORUS` from the heading grammar, and added a rule folding any
speech-less section into the one that follows.

Related discovery: `PROLOGUE` in *A Midsummer Night's Dream* is also a
character name, not a heading. The corpus does not respect the categories you
bring to it.

---

### 5. `score > 0` was the wrong test for "did this match?"

**Step 3 · found by: a small test fixture · cost: ~30 minutes**

`rank_bm25`'s `BM25Okapi` uses the classic IDF, `log((N − n + 0.5)/(n + 0.5))`,
which is **exactly zero** for a term occurring in half the corpus. A chunk can
therefore contain every word of the query and score zero. Filtering on
`score > 0` discarded those, so a single-term query on a mid-frequency word
returned *nothing at all*.

Found because a CLI test fixture happened to put a term in exactly half of six
chunks — the knife-edge a 2,067-chunk corpus hides.

*Fix:* the index stores per-chunk term sets; candidacy comes from term overlap
and the score only orders candidates. Verified like-for-like that all six
exact-phrase probes ranked identically before and after, so the change only
admitted chunks that were being discarded.

---

### 6. Resumability that only worked when nothing went wrong

**Step 5 · found by: an actual interruption · cost: ~960 re-embedded chunks
(a few cents) plus ~40 minutes**

The first corpus embedding run was killed by a timeout at 864 of 2,067 vectors.
The vectors were on disk — they are written per batch — but the index metadata
was written only *after the whole corpus finished*. So an interrupted run left
vectors with **no record of which corpus or model they belonged to**, and the
next run correctly treated the index as incompatible, dropped everything
already paid for, and started again.

> **Resumability that only survives a clean exit is not resumability.** I had
> written and tested the resumable path; I had not tested the interruption that
> makes it necessary.

*Fix:* the index is **claimed before any spending** (metadata written up front
with `complete: false`), rewritten `complete: true` when the pass finishes, and
`DenseRetriever` **refuses an incomplete index** rather than answering from a
partly-populated one. Nine regression tests, driven by an embedder that fails
mid-corpus.

---

### 7. A per-text limit that only spending could find

**Step 5 · found by: a failed paid run · cost: ~9 minutes and a few cents**

Bedrock's `cohere.embed-english-v3` endpoint rejects any single text over
**2048 characters**. Scene chunks run to ~3,500. The failure is a request-schema
validation, so `truncate: "END"` does not help and `--dry-run` could not catch
it — the dry run makes no calls.

Worse, the validation is per *request*: one over-long chunk fails the whole
batch, after earlier batches have been paid for.

The choices were truncating a third of the corpus, or re-chunking smaller —
and re-chunking changes every chunk id, orphaning the golden set.

*Fix:* switched to `cohere.embed-v4:0`, which takes the full chunk. Added a
configurable per-text ceiling checked locally, so `--dry-run` now catches this
class of failure for free, and the dry run reports the longest chunk.

---

### 8. The golden-set builder was biased — by a limitation I had documented and
not fixed

**Post-build · found by: re-reading my own docstring · cost: ~30 minutes**

`scriptrag golden add` drew candidates from BM25 only. I flagged that in the
command's own docstring at step 4 and moved on.

The bias is **not symmetric**. Label a semantic query from BM25's candidates and
the right answer may never appear at all — so it is never marked relevant, and
then *every* configuration scores worse than it should on that query. Labelling
*"the two brothers argue about the inheritance"* would have shown twenty
candidates, none of them correct: BM25 ranks the answer **103rd**.

A benchmark built that way does not measure retrieval. It measures agreement
with BM25.

*Fix:* the builder now draws from every built configuration and merges them with
the same RRF the hybrid arm uses, showing which arms found each candidate. The
correct answer for that query now appears at **position 3**.

---

### 10. The importer rejected six correct queries over line breaks

**Post-build · found by: the first real external import · cost: ~15 minutes**

A separate system wrote 51 queries against `eval/GOLDEN_SET_PROMPT.md`. The
first import verified 43 and rejected 8. Six of those rejections were **my
fault, not the author's**.

They had quoted across verse line breaks and joined the lines with a space,
which is what anyone quoting poetry does:

> `"Tomorrow, and tomorrow, and tomorrow, Creeps in this petty pace"`

The tell is the capitalised second half — `Creeps`, `And all the men`, `As
dreams`. In the corpus there is a **newline** where that comma-space is, and my
matcher did a literal substring comparison on normalised text.

I had already handled the analogous case for apostrophes: Gutenberg sets U+2019
and a person types U+0027, so both sides are folded. I simply had not thought of
line breaks as the same class of problem — *the quoter's convention differing
from the source's typography*.

*Fix:* collapse whitespace on both sides before matching. Verified count went
from 43 to **50 of 51**.

A second, smaller version of the same mistake: the play-name check compared
titles as substrings, so `RICHARD III` "disagreed" with `KING RICHARD THE THIRD`
and five perfectly correct queries carried a spurious warning. Titles are now
compared on significant words — a shared word means the same play, no shared
word means a real misattribution. That is the case the check exists for, and it
was being buried in noise.

**The remaining rejection was genuine and the importer was right:** *"Some are
born great, some achieve greatness"* appears in two passages of *Twelfth Night*
— Malvolio reads the forged letter in II.v and it is quoted back in V.i. A
phrase matching two passages cannot identify ground truth, so it was rejected
rather than guessed at.

> **The wider lesson:** a validation gate has two failure modes, and the
> expensive one is not the one you design for. I built this to reject bad
> ground truth, and it did. But it also rejected good ground truth for a
> formatting convention, and *that* failure is quieter — it does not look like
> a bug, it looks like the external author doing a mediocre job.

---

### 11. Thirteen queries produced a confidently wrong recommendation

**Post-build · found by: growing the golden set to 50 · cost: one wrong
recommendation, stated twice**

With 13 golden queries the semantic column read:

| | semantic MRR |
|---|---|
| dense | **0.667** |
| reranked | 0.550 |

From that I concluded, and told the user twice, that the right move was to
**route by query type** — lexical to the reranker, semantic to the dense arm —
because "no single configuration beats that split".

With 50 queries the same column reads:

| | semantic MRR |
|---|---|
| dense | 0.449 |
| **reranked** | **0.565** |

The ordering **reverses**. Reranking wins both categories, and routing by query
type would make the system worse than simply using the reranker.

The 13-query result was not a bug. It was six semantic queries, and six is not
enough to order two configurations separated by a tenth of a point. I did label
the caveat every time I quoted those numbers — *"not strong enough to tune on"*
— and then made a concrete recommendation from them anyway.

> **The lesson:** stating a caveat is not the same as acting on it. A number
> carrying "this is provisional" still ends up in a recommendation, a summary,
> and eventually a decision. If a sample is too small to conclude from, the
> honest output is *"I cannot tell yet"*, not a conclusion with a footnote.

*What changed:* nothing in the code — the harness was right both times. The
golden set grew from 13 to 50 queries, written by a separate system for
independence, and the conclusion changed with it. That is the harness doing
exactly its job.

---

### 12. Test assertions that were wrong, not the code

**Steps 2, 6 · found by: failing tests · cost: minor, but worth recording**

Three times a test failed and the code was right:

- A chunker test asserted the parser should collapse a whole scene, when
  `_merge_runt` only folds the trailing fragment. The name said one thing, the
  assertion another.
- A fusion test claimed "a small `k` makes fusion follow the first arm" and
  asserted the opposite of the arithmetic. Recomputing by hand showed my worked
  example was wrong, not RRF.
- A fusion test's expected winner tied with a filler chunk I had not accounted
  for.

*Why this matters:* the fusion tests are the ones that decide whether the
ordering logic is correct. A test that agrees with the implementation proves
nothing. Every metric and fusion test is now checked against a value computed by
hand and written into the test as a comment.

---

## Things that went right, and why

**The corpus fingerprint.** Every index is keyed to a hash over chunk ids, chunk
text, and the chunking settings. It made indexing idempotent, caught stale
artefacts, and became the version stamp on every evaluation result. Cheap to
build at step 3; paid for itself immediately at step 5, when a rebuild started
costing money.

**Verbatim-slice chunks.** Chunk text is always an exact substring of its
document. That single invariant is assertable over the whole corpus, and it
means offsets can be trusted for citation. It caught nothing directly — but it
made every other check possible, because "is this chunk right" reduces to a
string comparison.

**Reporting what was skipped.** Ingestion reports skip reasons, chunking reports
parse failures, `eval` names every query where a configuration found nothing,
and the importer names every locator it could not verify. Averages hide the
interesting cases; every one of the bugs above was found in the tail.

**Failing loudly on stale state.** The BM25 index refuses a fingerprint
mismatch. The vector index refuses a different model, different corpus, or an
incomplete build. `eval` refuses to run against a golden set referencing chunks
that no longer exist. In each case the alternative is not a crash — it is a
plausible wrong number.

---

## What this cost

| | |
|---|---|
| AWS spend, whole project | comfortably under **$1** |
| — embedding 2,067 chunks | ~$0.15, 22 Bedrock calls, 31 throttle retries |
| — re-embedding after the interruption | a few cents |
| — all reranking, across every eval run | pennies (priced per query) |
| Tests | 610 |
| Golden set | 50 queries, written independently, every locator verified |
| Slowest single lesson | the container mis-split — an hour, and a corrected claim |

---

## What I would do differently

**Write the sanity metrics first.** Text coverage, acts per play, and the
chunk-length distribution each found a bug that the test suite did not. They
took minutes to write and I wrote all three *after* the parser, in response to
something looking odd. They should have been the first thing built, because
their value is precisely that they have a known expected answer.

**Test the interruption, not just the resumption.** The resumable path was
written and tested at step 5. What was not tested was being killed halfway,
which is the only reason the path exists.

**Fix the flagged limitation before building on it.** The golden-set bias was
documented at step 4 and fixed after step 8. Everything measured in between was
measured against a set that could only have been labelled from BM25's view.

**Refuse to conclude from a sample that cannot support it.** The 13-query
golden set produced a recommendation that 50 queries reversed. I flagged the
caveat every time and made the recommendation anyway; the caveat did not stop
it propagating.

**Ask what a validation gate rejects that it should not.** I tested the
importer against deliberately bad input and it behaved correctly. I did not
test it against *correctly quoted* input formatted the way a human quotes
poetry, and that is what it got wrong.

**Treat "100%" as a smell.** Perfect coverage on the first run of a parser over
183,000 lines of Victorian-typeset Shakespeare should have prompted the question
"what would this metric look like if it were broken?" — which, in that case, was
*exactly the same*.
