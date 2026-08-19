"""Deciding whether a question is asking about words or about meaning.

The two query classes this project measures separately behave very differently,
and a reader typing into a chat box does not label which one they are asking.
This module makes that reading explicit, for two reasons.

**It is shown, not hidden.** The interface tells the reader how their question
was read and why. A classifier that silently changes the answer is impossible to
argue with; one that says *"read as lexical -- you quoted a phrase"* can be
corrected in a click.

**It does not pick the retriever.** That is the important part. The measured
result on 50 queries is that reranking wins *both* classes, so routing by query
type would make the system worse -- a conclusion this project reached the hard
way, having previously recommended the opposite from 13 queries. The reading
therefore drives explanation and presentation only. If it is wrong, the answer
is still produced by the configuration that measured best.

The signals are deliberately shallow and inspectable. Anything cleverer would be
a model whose behaviour is not covered by the evaluation harness.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

# Typographic quotes are deliberate: readers paste from editions that use them.
_QUOTED = re.compile(r"[\"“‘']([^\"”’']{6,})[\"”’']")  # noqa: RUF001

#: Openings that ask about wording. "The line about X" is the brief's own
#: example of a lexical query.
_LEXICAL_CUES = (
    "the line",
    "the quote",
    "the quotation",
    "the speech",
    "the phrase",
    "the words",
    "the passage that says",
    "who says",
    "who said",
    "which character says",
    "what is the line",
    "where does it say",
)

#: Openings that describe an event rather than quote one.
_SEMANTIC_CUES = (
    "the scene where",
    "the scene in which",
    "the part where",
    "the bit where",
    "the moment when",
    "where a character",
    "a character who",
    "the scene with",
)

#: Early Modern forms. Someone typing "thee" or "hath" is quoting, not
#: describing -- nobody paraphrases a scene in second-person singular. On this
#: corpus it is the single most reliable lexical signal there is.
_ARCHAIC = frozenset(
    {
        "thee",
        "thou",
        "thy",
        "thine",
        "hath",
        "doth",
        "art",
        "wilt",
        "shalt",
        "hast",
        "dost",
        "ere",
        "oft",
        "nay",
        "prithee",
        "wherefore",
        "whence",
        "tis",
        "twas",
        "o'er",
        "ne'er",
        "yon",
        "methinks",
        "anon",
    }
)

#: Verbs that describe action rather than wording; several of them together
#: mean the reader is retelling a scene from memory.
_NARRATIVE_WORDS = frozenset(
    {
        "argue",
        "argues",
        "argument",
        "kills",
        "kill",
        "dies",
        "death",
        "meets",
        "meet",
        "plots",
        "plot",
        "tricks",
        "trick",
        "confronts",
        "refuses",
        "banishes",
        "divides",
        "murders",
        "betrays",
        "disguises",
        "discovers",
        "persuades",
        "threatens",
        "wooes",
        "woos",
        "returns",
        "escapes",
        "pretends",
        "reveals",
        "accuses",
        "forgives",
        "mourns",
        "decides",
    }
)


class QueryReading(StrEnum):
    LEXICAL = "lexical"
    SEMANTIC = "semantic"


@dataclass(frozen=True, slots=True)
class Reading:
    """How a question was read, and the evidence for it."""

    kind: QueryReading
    confidence: float
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def explanation(self) -> str:
        head = (
            "Read as a lexical question - looking for particular words."
            if self.kind is QueryReading.LEXICAL
            else "Read as a semantic question - looking for what happens."
        )
        return f"{head} {'; '.join(self.reasons)}." if self.reasons else head


def read_query(query: str) -> Reading:
    """Classify a question, with the reasons that decided it.

    Confidence is a blunt three-step scale rather than a probability, because
    nothing here estimates one and presenting a number like 0.83 would imply a
    calibration that does not exist.
    """
    text = query.strip()
    lowered = text.casefold()
    lexical: list[str] = []
    semantic: list[str] = []

    if (quoted := _QUOTED.search(text)) is not None:
        lexical.append(f"you quoted {quoted.group(1)[:40]!r}")

    for cue in _LEXICAL_CUES:
        if cue in lowered:
            lexical.append(f"it opens with {cue!r}")
            break

    for cue in _SEMANTIC_CUES:
        if cue in lowered:
            semantic.append(f"it describes a scene ({cue!r})")
            break

    words = re.findall(r"[a-z']+", lowered)
    if archaic := _ARCHAIC.intersection(words):
        lexical.append(f"it uses the text's own English ({', '.join(sorted(archaic)[:2])})")

    if narrative := _NARRATIVE_WORDS.intersection(words):
        semantic.append(f"it narrates an action ({', '.join(sorted(narrative)[:2])})")

    if len(words) >= 12 and not lexical:
        semantic.append("it is long and descriptive")
    elif len(words) <= 10 and not semantic:
        lexical.append("it is short, like a remembered fragment")

    if len(lexical) > len(semantic):
        return Reading(QueryReading.LEXICAL, _confidence(len(lexical)), tuple(lexical))
    if len(semantic) > len(lexical):
        return Reading(QueryReading.SEMANTIC, _confidence(len(semantic)), tuple(semantic))

    # A genuine tie. Semantic is the safer default: a description searched as a
    # quotation finds nothing, whereas a quotation searched as a description
    # still finds it -- the reranker reads the words either way.
    return Reading(
        QueryReading.SEMANTIC,
        0.34,
        tuple(semantic) or ("nothing decisive either way, so treated as a description",),
    )


def _confidence(signals: int) -> float:
    return {1: 0.6, 2: 0.85}.get(signals, 0.95)
