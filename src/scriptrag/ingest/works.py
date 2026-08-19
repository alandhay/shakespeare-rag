"""Splitting a multi-work container file into individual works.

Project Gutenberg's *Complete Works of William Shakespeare* is one 5.6MB file
holding forty-odd works. One file must therefore become forty documents, not
one, or every chunk downstream would carry ``play="complete-works"`` and the
parse-coverage report would read "1 of 1 file" -- true, and useless.

The split is driven by the master table of contents rather than by pattern
-matching headings in the body. That ordering matters: the TOC states what
*should* be present, so a work we fail to locate is reported as missing instead
of silently vanishing into its neighbour. A body-scan approach cannot tell the
difference between "no such work" and "found everything".

Files that are not containers -- a single play per file, the shape this will
have once the corpus is per-play objects in S3 -- pass straight through as one
work, so the rest of the pipeline is indifferent to which layout it is fed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from scriptrag.logging import get_logger

log = get_logger(__name__)

_CONTENTS_HEADING = re.compile(r"^Contents\s*$", re.MULTILINE)
#: A play announces its acts as bare uppercase headings; poems never do.
_ACT_HEADING = re.compile(r"^ACT\s+[IVXLC]+\.?\s*$", re.MULTILINE)

#: How far into the file to look for the master table of contents.
_TOC_SCAN_CHARS = 8_000
#: Below this many located works we assume the file is not a container.
_MIN_WORKS_FOR_CONTAINER = 3
#: A play must show at least this many act headings to be classified as one.
_MIN_ACT_HEADINGS = 2
#: How many leading lines to consider when looking for a single work's title.
_TITLE_SCAN_LINES = 3
#: A genuine work opening is followed by front matter within roughly this far.
_FRONT_MATTER_WINDOW_CHARS = 400
#: The blocks that mark a work opening, as opposed to a line that merely
#: happens to read like a title.
_FRONT_MATTER_HEADING = re.compile(
    r"^(?:Contents|Dramatis Person\w*)[ 	]*$", re.MULTILINE | re.IGNORECASE
)


class WorkKind(StrEnum):
    """How a work should be chunked.

    ``PLAY`` gets the act/scene/speaker parser. ``POEM`` has no such structure
    and takes the fallback path, so it is still retrievable but never pretends
    to carry act or speaker metadata.
    """

    PLAY = "play"
    POEM = "poem"


@dataclass(frozen=True, slots=True)
class Work:
    """One work carved out of a container, with its offsets in the container text."""

    #: The work's own heading line -- its actual printed title, and the value
    #: that ends up in chunk metadata.
    title: str
    text: str
    char_start: int
    char_end: int
    kind: WorkKind
    ordinal: int
    #: The table-of-contents entry that led us here, when it differs from the
    #: heading. Kept so the catalogue name is not lost, e.g. "KING RICHARD THE
    #: SECOND" for a work headed "THE LIFE AND DEATH OF KING RICHARD THE SECOND".
    toc_title: str | None = None


@dataclass(frozen=True, slots=True)
class SplitReport:
    """Outcome of one split, including what the TOC promised but did not deliver."""

    works: list[Work]
    toc_titles: list[str]
    missing_titles: list[str]
    was_container: bool
    #: Titles located only by a fallback match, with no front matter following.
    #: Not necessarily wrong, but the boundary is worth eyeballing.
    weak_matches: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        """Fraction of TOC titles actually located. 1.0 when there was no TOC."""
        if not self.toc_titles:
            return 1.0
        return len(self.works) / len(self.toc_titles)


def looks_like_title(line: str) -> bool:
    """True for a plausible table-of-contents entry.

    Uppercase-only is the discriminator: Gutenberg sets work titles in caps and
    nothing else in the surrounding matter is. Digits and punctuation are
    tolerated (``KING HENRY THE EIGHTH``, ``TWELFTH NIGHT; OR, WHAT YOU WILL``).
    """
    stripped = line.strip()
    if not (3 <= len(stripped) <= 120):
        return False
    if not any(char.isalpha() for char in stripped):
        return False
    return stripped == stripped.upper()


def classify(text: str) -> WorkKind:
    """Decide whether a work is a play or a poem by looking for act headings.

    Heuristic rather than a hard-coded list of poem titles, so a corpus that is
    not Shakespeare still classifies correctly.
    """
    return WorkKind.PLAY if len(_ACT_HEADING.findall(text)) >= _MIN_ACT_HEADINGS else WorkKind.POEM


def leading_title(text: str) -> str | None:
    """The work's own title from its first line, or ``None`` if it has none.

    A file holding a single work has no table of contents to name it. Falling
    back to the filename would put ``07-the-tragedy-of-hamlet-prince-of-denmark``
    into the ``play`` metadata of every chunk, so the heading the work already
    carries is used in preference. Both an exported work and a stock
    single-play Gutenberg file open with that heading.

    Only the first few lines are considered: a title appears at the very top or
    not at all, and scanning further would eventually hit a speaker cue, which
    is also uppercase.
    """
    for line in text.lstrip().splitlines()[:_TITLE_SCAN_LINES]:
        if not line.strip():
            continue
        return line.strip() if looks_like_title(line) else None
    return None


def _extract_toc(text: str) -> tuple[list[str], int]:
    """Return ``(titles, offset_just_past_the_toc)``. Empty list if there is no TOC.

    Scanning stops at the first blank line, the first non-title line, or the
    first repeated title -- the last of which is what actually terminates the
    Shakespeare TOC, since the first work heading immediately re-states the
    first entry.
    """
    heading = _CONTENTS_HEADING.search(text, 0, _TOC_SCAN_CHARS)
    if heading is None:
        return [], 0

    titles: list[str] = []
    seen: set[str] = set()
    cursor = heading.end() + 1  # step over the newline ending "Contents"

    while cursor < len(text):
        newline = text.find("\n", cursor)
        end = len(text) if newline == -1 else newline
        line = text[cursor:end]
        candidate = line.strip()

        if not candidate or not looks_like_title(line) or candidate in seen:
            break

        titles.append(candidate)
        seen.add(candidate)
        cursor = end + 1

    return titles, cursor


def _find_work_heading(text: str, title: str, cursor: int) -> tuple[int, str, bool] | None:
    """Locate where the work called ``title`` actually begins.

    Returns ``(offset, heading_text, is_strong_match)``, or ``None`` if the
    title is nowhere to be found after ``cursor``.

    Matching a *line* is not the same as matching a *heading*, and the
    difference is not academic. The table of contents lists ``KING RICHARD THE
    SECOND``; the body heading reads ``THE LIFE AND DEATH OF KING RICHARD THE
    SECOND``, and the first entry of that play's cast list is the character
    ``KING RICHARD THE SECOND`` -- an exact whole-line match, thirty-one lines
    past the real heading. Naive exact matching therefore silently handed those
    thirty-one lines (title, contents block and all) to the *previous* play and
    started this one mid-front-matter, while still reporting the work as found.

    So two things happen here. A candidate line may carry an all-caps prefix,
    which catches the longer ceremonial form of a title. And a candidate is
    "strong" only if a ``Contents`` or ``Dramatis Personae`` block follows it
    shortly after -- the signature of a genuine work opening, which a cast-list
    entry does not have. Strong matches win regardless of position; a weak
    match is still used, but is reported so it can be looked at.
    """
    # Optional all-caps prefix, e.g. "THE LIFE AND DEATH OF " before the title.
    pattern = re.compile(rf"^(?:[A-Z][^a-z\n]*?)?{re.escape(title)}[ \t]*$", re.MULTILINE)
    candidates = [(m.start(), m.group(0).strip()) for m in pattern.finditer(text, cursor)]
    if not candidates:
        return None

    for position, heading in candidates:
        window = text[position : position + _FRONT_MATTER_WINDOW_CHARS]
        if _FRONT_MATTER_HEADING.search(window):
            return position, heading, True
    position, heading = candidates[0]
    return position, heading, False


def split_container(text: str, *, fallback_title: str) -> SplitReport:
    """Split ``text`` into works, or return it whole if it is not a container.

    ``fallback_title`` is used when the file holds a single work and therefore
    has no TOC entry to name it -- conventionally the filename stem.
    """
    titles, body_start = _extract_toc(text)

    located: list[tuple[str, str, int]] = []
    missing: list[str] = []
    weak: list[str] = []
    cursor = body_start
    for title in titles:
        found = _find_work_heading(text, title, cursor)
        if found is None:
            missing.append(title)
            continue
        position, heading, strong = found
        if not strong:
            weak.append(heading)
        located.append((title, heading, position))
        cursor = position + len(heading)

    if len(located) < _MIN_WORKS_FOR_CONTAINER:
        # Not a container: one file, one work. Any partial TOC match was a
        # coincidence, so it is discarded rather than half-applied.
        return SplitReport(
            works=[
                Work(
                    title=leading_title(text) or fallback_title,
                    text=text,
                    char_start=0,
                    char_end=len(text),
                    kind=classify(text),
                    ordinal=0,
                )
            ],
            toc_titles=[],
            missing_titles=[],
            was_container=False,
        )

    works: list[Work] = []
    for ordinal, (toc_title, heading, start) in enumerate(located):
        end = located[ordinal + 1][2] if ordinal + 1 < len(located) else len(text)
        body = text[start:end].strip()
        if not body:
            missing.append(toc_title)
            continue
        works.append(
            Work(
                # The heading, not the catalogue entry: a standalone file can
                # only ever see the heading, and the two paths must agree.
                title=heading,
                text=body,
                char_start=start,
                char_end=end,
                kind=classify(body),
                ordinal=ordinal,
                toc_title=toc_title if toc_title != heading else None,
            )
        )

    # A poem has no cast list, so the absence of front matter after its heading
    # is expected, not suspicious. Only a *play* located without one is worth
    # flagging, since that is the shape the Richard II mis-match took.
    play_titles = {w.title for w in works if w.kind is WorkKind.PLAY}
    weak = [title for title in weak if title in play_titles]

    if missing:
        log.warning("works.missing_from_body", count=len(missing), titles=missing)
    if weak:
        log.warning("works.weak_heading_match", count=len(weak), titles=weak)

    return SplitReport(
        works=works,
        toc_titles=titles,
        missing_titles=missing,
        was_container=True,
        weak_matches=weak,
    )
