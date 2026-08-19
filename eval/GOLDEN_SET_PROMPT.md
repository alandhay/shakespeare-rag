# Prompt: write a golden set for a Shakespeare retrieval benchmark

Paste everything below the line into a separate system. Its output goes back
through `scriptrag golden import`, which resolves each locator to a chunk id and
rejects anything it cannot verify.

Written to be given to a system that has **not** seen this retrieval system, its
code, or its results. That independence is the point: a benchmark authored by
the same person who built the thing being measured tends to ask the questions it
can already answer.

---

You are writing an evaluation set for a retrieval system over the complete works
of Shakespeare. Your queries will be used to measure how well several different
retrieval strategies work. Write them as an examiner, not as an advocate.

## The corpus

Project Gutenberg's *Complete Works of William Shakespeare* (eBook #100), split
into 44 works and then into **2,067 passages**. A passage is normally one whole
scene; scenes longer than about 800 tokens are cut on speaker turns, never
mid-speech. A typical passage is 400–900 words and contains a run of dialogue,
often with the scene heading and opening stage direction.

The 38 plays:

ALL'S WELL THAT ENDS WELL · ANTONY AND CLEOPATRA · AS YOU LIKE IT · THE COMEDY
OF ERRORS · CORIOLANUS · CYMBELINE · HAMLET · HENRY IV PART 1 · HENRY IV PART 2
· HENRY V · HENRY VI PART 1 · HENRY VI PART 2 · HENRY VI PART 3 · HENRY VIII ·
KING JOHN · JULIUS CAESAR · KING LEAR · LOVE'S LABOUR'S LOST · MACBETH ·
MEASURE FOR MEASURE · THE MERCHANT OF VENICE · THE MERRY WIVES OF WINDSOR · A
MIDSUMMER NIGHT'S DREAM · MUCH ADO ABOUT NOTHING · OTHELLO · PERICLES · RICHARD
II · RICHARD III · ROMEO AND JULIET · THE TAMING OF THE SHREW · THE TEMPEST ·
TIMON OF ATHENS · TITUS ANDRONICUS · TROILUS AND CRESSIDA · TWELFTH NIGHT · THE
TWO GENTLEMEN OF VERONA · THE TWO NOBLE KINSMEN · THE WINTER'S TALE

Plus six non-dramatic works: THE SONNETS · A LOVER'S COMPLAINT · THE PASSIONATE
PILGRIM · THE PHOENIX AND THE TURTLE · THE RAPE OF LUCRECE · VENUS AND ADONIS

## What to produce

**50 queries**, as JSON Lines — one object per line, no wrapping array, no
markdown fences, no commentary before or after. Each object:

```json
{"query": "the line about the quality of mercy", "query_type": "lexical", "locators": ["The quality of mercy is not strain'd"], "work": "THE MERCHANT OF VENICE", "act": "ACT IV", "scene": "SCENE I", "note": "Portia at the trial."}
```

| field | meaning |
|---|---|
| `query` | What a person would actually type. Lowercase, no quotation marks, no play name unless a person would really include one. |
| `query_type` | `lexical` or `semantic` — see below. |
| `locators` | 1–3 **verbatim** phrases from the passage that answers the query. This is how the passage is identified; see the rules. |
| `work` | The play or poem, from the list above. |
| `act` / `scene` | e.g. `ACT IV` / `SCENE I`. Omit for the poems. |
| `note` | One short line: why this passage answers it, or what makes the query hard. |

## The two query types

The whole point of the benchmark is that these behave differently, so produce
**25 of each**.

**`lexical`** — the person half-remembers *wording* and wants the passage
containing it. They may misquote slightly, use modern spelling, or drop a word.

> *the line about the quality of mercy*
> *tomorrow and tomorrow and tomorrow speech*
> *what's the one about a horse and a kingdom*

**`semantic`** — the person remembers *what happens* and can describe it, but
shares little or no vocabulary with the text. This is the harder half and the
more valuable.

> *the scene where the two brothers argue about the inheritance*
> *a woman disguises herself as a man to serve a duke she loves*
> *a general is stabbed by a group of senators*

A good semantic query is one where a keyword search would plausibly fail.
Describe the *situation*, not the words. If your query happens to reuse
distinctive vocabulary from the passage, it is really a lexical query — either
relabel it or rewrite it.

## Rules for locators — read this part twice

A locator is a phrase copied **exactly** from the text, which is used to find
the passage automatically. Get these wrong and the query is discarded.

1. **Verbatim.** Copy the words as Shakespeare wrote them, not a paraphrase and
   not a modernisation. If you are not certain of the exact wording, choose a
   different, shorter phrase you *are* certain of.
2. **Six to twelve words.** Shorter risks matching several passages; longer
   risks a transcription slip.
3. **Distinctive.** It must appear in exactly one passage in the whole corpus.
   Avoid common phrases (`my lord`, `what news`) and avoid formulae that recur
   across the histories.
4. **Apostrophes and spelling as printed** — `strain'd`, `o'er`, `'tis`. The
   importer normalises typographic apostrophes, so `'` is fine for `'`.
5. **From the passage that actually answers the query.** For a semantic query
   that means a line inside the scene you mean, not a famous line from elsewhere
   in the play.
6. **Several locators when several passages genuinely answer.** Some questions
   have more than one right answer — a quarrel spanning two halves of a long
   scene, or a motif appearing in two scenes. Give one locator per passage. Do
   not pad: two passages only if both are genuinely correct.

## What makes this set useful

- **Spread it out.** At least 20 different works. No more than four queries from
  any one play. Deliberately include the less famous ones — *Timon*, *Two Noble
  Kinsmen*, *King John*, *Cymbeline*, *Pericles*, *Troilus* — since a benchmark
  made only of famous speeches measures fame, not retrieval.
- **Vary the difficulty.** Roughly a third should be easy, a third moderate, a
  third genuinely hard. Include a few you expect *any* system to fail.
- **Include 2–4 queries over the poems**, which have no acts, scenes or
  speakers.
- **Write how people actually type** — fragments, hedges, half-memories.
  *"something about music and love at the start of a play"* is a better query
  than *"Orsino's opening soliloquy on music as the food of love"*.
- **Do not tune for or against keyword matching.** Do not deliberately avoid
  words from the text, and do not deliberately reuse them. Write the query a
  person would write; whether it happens to share vocabulary is the thing being
  measured, and steering it in either direction wrecks the measurement.

## What to avoid

- Queries whose answer is ambiguous across the corpus (*"a scene with a king"*
  — dozens qualify). The ground truth must be defensible to someone who knows
  the plays.
- Invented or misremembered lines. If unsure, pick a different passage.
- Locators drawn from a scene's opening stage direction alone, which is often
  near-identical between scenes.
- Meta queries about the corpus (*"how many plays are there"*) — this is a
  passage-retrieval benchmark.
- Any commentary in your output. JSON Lines only, 50 lines.
