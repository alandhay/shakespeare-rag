"""Reassembling a retrieved chunk back into the whole passage it came from.

Retrieval returns a *chunk*, which is the unit the index works in. A reader
asking "which scene is this?" wants the unit the *work* is written in: the whole
scene, the whole sonnet. Those are different things, and the gap between them is
this module's job.

The reassembly is exact rather than approximate because of an invariant asserted
over the whole corpus at chunking time: **a chunk's text is a verbatim slice of
its document**, recorded as ``char_start``/``char_end``. So the full passage is
not stitched together from chunk texts -- which would lose whatever fell between
two parts -- it is re-sliced from the source document across the span the parts
cover. Anything the chunker skipped is therefore restored here rather than
silently dropped a second time.

Four passage kinds, because the corpus genuinely contains four shapes:

**Scenes.** A play chunk knows its act and scene, so its siblings are every
chunk sharing that ``(doc_id, act, scene)``. Their combined span is the scene.

**Sonnets and numbered sections.** ``THE SONNETS`` is one document holding 154
poems, and returning all of it because one line matched would be useless. The
numbering is part of the text -- a line holding nothing but ``1`` -- so sections
are cut on those markers.

**Short poems entire.** *The Phoenix and the Turtle* is 2,000 characters with no
internal divisions. The whole poem is the unit, and returning it complete is
both correct and cheap.

**Long poems as excerpts.** *Venus and Adonis* runs to 58,000 characters with no
numbering. There is no honest whole smaller than the work, so the matched chunk
is returned flagged ``complete=False`` with its neighbours available. Pretending
a stanza group is a complete work would be a lie the reader cannot check.

**One chunk can belong to several passages.** A chunk of ``THE SONNETS`` covers
four or five whole sonnets, so the chunk alone cannot say which one was meant.
:meth:`PassageAssembler.passage_for` therefore takes the query text and picks
the section that best matches it, falling back to the section the chunk opens
in. Getting this wrong is not visible in the output -- it returns a real sonnet,
correctly typeset, that simply is not the one asked for.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from scriptrag.index.tokenize import normalise
from scriptrag.logging import get_logger
from scriptrag.models import Chunk, RawDocument

log = get_logger(__name__)

#: A line holding nothing but a number -- arabic or roman -- starts a new
#: numbered section. This is how Gutenberg sets the sonnets and *The Passionate
#: Pilgrim*; a trailing full stop appears in some works and not others.
_SECTION_MARKER = re.compile(r"^[ \t]*(\d{1,3}|[IVXLC]{1,7})\.?[ \t]*$", re.MULTILINE)

#: Below this many characters a "section" is a typesetting artefact rather than
#: a poem -- a stray numeral in a dedication, most often.
_MIN_SECTION_CHARS = 120

#: A poem with no internal numbering is returned whole up to this size. Above
#: it, the reader gets an excerpt rather than 1,200 lines of narrative verse.
_WHOLE_POEM_MAX_CHARS = 25_000

_WORD = re.compile(r"[a-z0-9]+")


class PassageKind(StrEnum):
    """What sort of whole a passage represents."""

    SCENE = "scene"
    SONNET = "sonnet"
    SECTION = "section"
    POEM = "poem"
    EXCERPT = "excerpt"


@dataclass(frozen=True, slots=True)
class Passage:
    """A complete unit of the work, reassembled from one or more chunks."""

    passage_id: str
    kind: PassageKind
    work: str
    work_kind: str
    text: str
    char_start: int
    char_end: int
    chunk_ids: tuple[str, ...]
    #: False when this is a fragment of something larger with no natural unit,
    #: which the reader is told rather than left to assume.
    complete: bool
    act: str | None = None
    scene: str | None = None
    location: str | None = None
    characters: tuple[str, ...] = ()
    #: Label of a numbered section, e.g. the sonnet's number.
    label: str = ""
    #: Position among the sibling passages of the same work, for prev/next.
    ordinal: int = 0
    sibling_count: int = 1

    @property
    def citation(self) -> str:
        """A human attribution line, e.g. ``The Merchant of Venice, Act IV, Scene I``."""
        parts = [title_case(self.work)]
        if self.kind is PassageKind.SONNET and self.label:
            parts.append(f"Sonnet {self.label}")
        elif self.kind is PassageKind.SECTION and self.label:
            parts.append(self.label)
        if self.act:
            parts.append(title_case(self.act))
        if self.scene:
            parts.append(title_case(self.scene))
        return ", ".join(parts)

    @property
    def line_count(self) -> int:
        return self.text.count("\n") + 1 if self.text else 0


_ROMAN = re.compile(r"^[IVXLC]+$")
_SMALL_WORDS = frozenset({"of", "the", "and", "a", "an", "in", "to", "or", "on"})


def title_case(value: str) -> str:
    """Render a shouted corpus heading readably, leaving mixed case alone.

    Gutenberg sets titles and headings in capitals. Lowercasing wholesale would
    mangle a title already typeset properly, so this only acts on text that is
    entirely uppercase. Roman numerals keep their case -- ``ACT IV`` must not
    become ``Act Iv`` -- and the first word is always capitalised, so
    ``THE WINTER'S TALE`` does not open with a lowercase article.
    """
    if not value or any(c.islower() for c in value):
        return value
    words = value.split(" ")
    return " ".join(_title_case_word(word, first=index == 0) for index, word in enumerate(words))


def _title_case_word(word: str, *, first: bool) -> str:
    stripped = word.strip(".,;:")
    if stripped and _ROMAN.match(stripped):
        return word
    lowered = word.lower()
    if not first and lowered.strip(".,;:") in _SMALL_WORDS:
        return lowered
    return lowered.capitalize()


@dataclass(frozen=True, slots=True)
class _Span:
    """One reassembled span before it is turned into a Passage."""

    key: str
    kind: PassageKind
    start: int
    end: int
    chunk_ids: tuple[str, ...]
    complete: bool
    label: str = ""


class PassageAssembler:
    """Maps a retrieved chunk back to the whole passage that contains it.

    Built once from the chunk record and the ingested documents, then queried
    per request. Holding the document text in memory is what makes the exact
    re-slice possible; the whole corpus is about 5 MB, so this is cheaper than
    any scheme that avoids it.
    """

    def __init__(self, chunks: Sequence[Chunk], documents: Iterable[RawDocument]) -> None:
        self._text: dict[str, str] = {doc.doc_id: doc.text for doc in documents}
        self._chunks: dict[str, Chunk] = {chunk.chunk_id: chunk for chunk in chunks}
        #: A chunk may sit inside several spans -- see the module docstring.
        self._spans_of_chunk: dict[str, list[_Span]] = {}
        self._spans_of_doc: dict[str, list[_Span]] = {}
        self._build(chunks)

    # ------------------------------------------------------------- building --

    def _build(self, chunks: Sequence[Chunk]) -> None:
        by_doc: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            by_doc.setdefault(chunk.doc_id, []).append(chunk)

        for doc_id, doc_chunks in by_doc.items():
            text = self._text.get(doc_id)
            if text is None:
                # A chunk whose document was not ingested cannot be expanded.
                # Falling back to the chunk's own text keeps the request
                # answerable rather than failing it outright.
                log.warning("passage.document_missing", doc_id=doc_id)
                spans = [self._lone_span(chunk) for chunk in doc_chunks]
            elif any(chunk.act or chunk.scene for chunk in doc_chunks):
                spans = self._scene_spans(doc_chunks)
            else:
                spans = self._poem_spans(doc_chunks, text)

            spans.sort(key=lambda span: span.start)
            self._spans_of_doc[doc_id] = spans
            for span in spans:
                for chunk_id in span.chunk_ids:
                    self._spans_of_chunk.setdefault(chunk_id, []).append(span)

    @staticmethod
    def _lone_span(chunk: Chunk) -> _Span:
        return _Span(
            key=chunk.chunk_id,
            kind=PassageKind.EXCERPT,
            start=chunk.char_start,
            end=chunk.char_end,
            chunk_ids=(chunk.chunk_id,),
            complete=False,
        )

    @staticmethod
    def _scene_spans(chunks: Sequence[Chunk]) -> list[_Span]:
        """One span per (act, scene), covering every part of it."""
        grouped: dict[tuple[str, str], list[Chunk]] = {}
        for chunk in chunks:
            grouped.setdefault((chunk.act or "", chunk.scene or ""), []).append(chunk)

        spans: list[_Span] = []
        for (act, scene), members in grouped.items():
            ordered = sorted(members, key=lambda c: c.char_start)
            spans.append(
                _Span(
                    key=f"{act}|{scene}",
                    kind=PassageKind.SCENE,
                    start=min(c.char_start for c in ordered),
                    end=max(c.char_end for c in ordered),
                    chunk_ids=tuple(c.chunk_id for c in ordered),
                    complete=True,
                )
            )
        return spans

    def _poem_spans(self, chunks: Sequence[Chunk], text: str) -> list[_Span]:
        """Cut a poem on its own numbering; else whole if short, else excerpts."""
        ordered = sorted(chunks, key=lambda c: c.char_start)
        boundaries = self._section_boundaries(text)

        if boundaries:
            spans: list[_Span] = []
            for index, (start, end, label) in enumerate(boundaries):
                members = [c for c in ordered if c.char_start < end and c.char_end > start]
                if not members:
                    continue
                spans.append(
                    _Span(
                        key=f"section-{index:04d}",
                        kind=PassageKind.SONNET if label.isdigit() else PassageKind.SECTION,
                        start=start,
                        end=end,
                        chunk_ids=tuple(c.chunk_id for c in members),
                        complete=True,
                        label=label,
                    )
                )
            return spans

        if len(text) <= _WHOLE_POEM_MAX_CHARS:
            # No divisions and short enough to hand back entire, which is the
            # honest unit for something like *The Phoenix and the Turtle*.
            return [
                _Span(
                    key="whole",
                    kind=PassageKind.POEM,
                    start=0,
                    end=len(text),
                    chunk_ids=tuple(c.chunk_id for c in ordered),
                    complete=True,
                )
            ]

        return [self._lone_span(chunk) for chunk in ordered]

    @staticmethod
    def _section_boundaries(text: str) -> list[tuple[int, int, str]]:
        """Character spans of each numbered section, plus its marker.

        Returns an empty list when the numbering is too sparse to be real -- a
        single stray numeral in a dedication is not a table of contents.
        """
        markers = [(m.start(), m.group(1)) for m in _SECTION_MARKER.finditer(text)]
        if len(markers) < 2:
            return []

        spans: list[tuple[int, int, str]] = []
        for index, (start, label) in enumerate(markers):
            end = markers[index + 1][0] if index + 1 < len(markers) else len(text)
            if end - start >= _MIN_SECTION_CHARS:
                spans.append((start, end, label))
        return spans if len(spans) >= 2 else []

    # -------------------------------------------------------------- queries --

    def passage_for(self, chunk_id: str, *, query: str = "") -> Passage | None:
        """The whole passage containing this chunk, or None if unknown.

        ``query`` disambiguates when the chunk spans several passages, which is
        routine for the sonnets: a single chunk covers four or five of them, so
        the chunk id alone cannot identify which one the reader wants.
        """
        chunk = self._chunks.get(chunk_id)
        candidates = self._spans_of_chunk.get(chunk_id)
        if chunk is None or not candidates:
            return None
        return self._to_passage(chunk, self._choose(candidates, chunk, query))

    def _choose(self, candidates: list[_Span], chunk: Chunk, query: str) -> _Span:
        """Pick the span the reader most likely meant."""
        if len(candidates) == 1:
            return candidates[0]

        terms = {word for word in _WORD.findall(normalise(query).casefold()) if len(word) > 2}
        if terms:
            text = self._text.get(chunk.doc_id, "")

            def overlap(span: _Span) -> tuple[int, int]:
                body = normalise(text[span.start : span.end]).casefold()
                found = sum(1 for term in terms if term in body)
                # Ties break toward the earlier span, so the answer is stable.
                return found, -span.start

            best = max(candidates, key=overlap)
            if overlap(best)[0] > 0:
                return best

        # Nothing to go on: the span the chunk opens in is the least surprising.
        return min(candidates, key=lambda span: abs(span.start - chunk.char_start))

    def neighbours(self, passage: Passage) -> tuple[Passage | None, Passage | None]:
        """The passages either side of this one within the same work."""
        doc_id = passage.passage_id.split("::", 1)[0]
        siblings = self._spans_of_doc.get(doc_id, [])
        position = passage.ordinal
        if not siblings or not 0 <= position < len(siblings):
            return None, None

        def at(index: int) -> Passage | None:
            if not 0 <= index < len(siblings):
                return None
            neighbour = siblings[index]
            first = self._chunks.get(neighbour.chunk_ids[0])
            return self._to_passage(first, neighbour) if first is not None else None

        return at(position - 1), at(position + 1)

    def _to_passage(self, chunk: Chunk, span: _Span) -> Passage:
        text = self._text.get(chunk.doc_id)
        body = text[span.start : span.end].strip("\n") if text is not None else chunk.text

        members = [self._chunks[cid] for cid in span.chunk_ids if cid in self._chunks]
        characters: list[str] = []
        for member in members:
            for name in member.characters_present:
                if name not in characters:
                    characters.append(name)

        siblings = self._spans_of_doc.get(chunk.doc_id, [])
        ordinal = next((i for i, s in enumerate(siblings) if s.key == span.key), 0)

        # Scene metadata comes from a member of *this* span, not from whichever
        # chunk was retrieved -- they differ when a chunk straddles a boundary.
        anchor = members[0] if members else chunk

        return Passage(
            passage_id=f"{chunk.doc_id}::{span.key}",
            kind=span.kind,
            work=chunk.play,
            work_kind=chunk.work_kind,
            text=body,
            char_start=span.start,
            char_end=span.end,
            chunk_ids=span.chunk_ids,
            complete=span.complete,
            act=anchor.act,
            scene=anchor.scene,
            location=next((m.location for m in members if m.location), None),
            characters=tuple(characters),
            label=span.label,
            ordinal=ordinal,
            sibling_count=len(siblings) or 1,
        )
