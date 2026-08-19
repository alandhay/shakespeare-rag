"""Turning parsed works into retrievable chunks.

The chunking rule, in order of preference:

1. **A scene is a chunk.** It is a self-contained unit of action, which is
   exactly what a query like *"the scene where the two brothers argue about the
   inheritance"* is asking for.
2. **A scene over the token budget is split on speaker turns.** The cut always
   falls in the gap between one character finishing and the next starting, so
   no chunk ever begins or ends mid-speech.
3. **A single speech over the budget is left whole.** Cutting it would break
   rule 2, and an oversized chunk is a smaller problem than a truncated one.
   These are counted and reported rather than hidden.
4. **A poem is cut on blank lines**, claiming no act, scene or speaker
   metadata, because it has none.

Chunk text is always a verbatim slice of the parent document. Nothing is
rewritten, joined or reflowed, so ``char_start``/``char_end`` can be trusted
for citation and the invariant is cheap to assert in tests.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator

from scriptrag.chunk.parser import ParsedWork, Scene, Turn, characters_in, parse_work
from scriptrag.config import ChunkingConfig
from scriptrag.ingest.service import slugify
from scriptrag.ingest.works import WorkKind
from scriptrag.logging import get_logger, log_duration
from scriptrag.models import (
    Chunk,
    ChunkKind,
    ChunkReport,
    RawDocument,
    WorkParseResult,
)

log = get_logger(__name__)

#: Poems are cut on blank lines, which in verse means stanza boundaries.
_STANZA_BREAK = re.compile(r"\n[ \t]*\n")
#: Keeps a chunk id readable when a play's title is long.
_MAX_SLUG_CHARS = 40


def estimate_tokens(text: str, chars_per_token: float) -> int:
    """Approximate token count.

    Deliberately a divisor rather than a real tokenizer: the budget only needs
    to be consistent, the embedding model's tokenizer is not available offline,
    and pulling one in for a length heuristic would be a poor trade. The
    divisor lives in config so it can be recalibrated against real usage.
    """
    return math.ceil(len(text) / chars_per_token) if text else 0


class Chunker:
    """Produces chunks from raw documents. Stateless apart from its config."""

    def __init__(self, config: ChunkingConfig) -> None:
        self._config = config

    def run(self, documents: list[RawDocument]) -> ChunkReport:
        """Chunk every document, recording per-work parse statistics."""
        report = ChunkReport()
        with log_duration(log, "chunk.run", n_documents=len(documents)) as span:
            for document in documents:
                self._chunk_document(document, report)
            span["n_chunks"] = report.n_chunks
            span["parsed"] = len(report.parsed)
            span["failed"] = len(report.failed)
        return report

    def _chunk_document(self, document: RawDocument, report: ChunkReport) -> None:
        kind = WorkKind(document.work_kind)
        parsed = parse_work(document.text, title=document.title, kind=kind)

        if not parsed.ok:
            report.works.append(
                WorkParseResult(
                    doc_id=document.doc_id,
                    title=document.title,
                    work_kind=document.work_kind,
                    ok=False,
                    failure=parsed.failure,
                )
            )
            log.warning(
                "chunk.parse_failed",
                doc_id=document.doc_id,
                title=document.title,
                reason=parsed.failure,
            )
            return

        chunks = list(
            self._poem_chunks(document)
            if kind is WorkKind.POEM
            else self._play_chunks(document, parsed)
        )
        report.chunks.extend(chunks)

        covered = sum(chunk.char_count for chunk in chunks)
        report.works.append(
            WorkParseResult(
                doc_id=document.doc_id,
                title=document.title,
                work_kind=document.work_kind,
                ok=True,
                n_acts=len(parsed.acts),
                n_scenes=len(parsed.scenes),
                n_speeches=parsed.n_speeches,
                n_chunks=len(chunks),
                n_split_scenes=sum(1 for c in chunks if c.part_count > 1 and c.part_index == 0),
                n_oversized=sum(1 for c in chunks if c.kind == ChunkKind.OVERSIZED_SPEECH),
                n_speakers=len(parsed.speakers),
                coverage=covered / len(document.text) if document.text else 0.0,
            )
        )

    # ---------------------------------------------------------------- plays --

    def _play_chunks(self, document: RawDocument, parsed: ParsedWork) -> Iterator[Chunk]:
        for scene_index, scene in enumerate(parsed.scenes):
            groups = self._group_turns(document.text, scene)
            for part_index, turns in enumerate(groups):
                yield self._build_chunk(
                    document=document,
                    parsed=parsed,
                    scene=scene,
                    scene_index=scene_index,
                    turns=turns,
                    part_index=part_index,
                    part_count=len(groups),
                )

    def _group_turns(self, text: str, scene: Scene) -> list[tuple[Turn, ...]]:
        """Split a scene's turns into budget-sized groups.

        Returns one group when the scene already fits. A single turn larger
        than the budget becomes a group of its own rather than being cut.
        """
        if not scene.turns:
            return []

        budget = self._config.max_tokens
        whole = estimate_tokens(
            text[scene.char_start : scene.char_end], self._config.chars_per_token
        )
        if whole <= budget:
            return [scene.turns]

        groups: list[tuple[Turn, ...]] = []
        current: list[Turn] = []
        current_tokens = 0
        for turn in scene.turns:
            turn_tokens = estimate_tokens(
                text[turn.char_start : turn.char_end], self._config.chars_per_token
            )
            if current and current_tokens + turn_tokens > budget:
                groups.append(tuple(current))
                # Carry the tail of the previous group forward so a split does
                # not strand a reply from the line it answers.
                overlap = self._config.overlap_turns
                current = list(current[-overlap:]) if overlap else []
                current_tokens = sum(
                    estimate_tokens(text[t.char_start : t.char_end], self._config.chars_per_token)
                    for t in current
                )
            current.append(turn)
            current_tokens += turn_tokens
        if current:
            groups.append(tuple(current))

        return self._merge_runt(groups, text)

    def _merge_runt(
        self, groups: list[tuple[Turn, ...]], text: str
    ) -> list[tuple[Turn, ...]]:
        """Fold a too-small trailing group back into its predecessor.

        Splitting on a budget routinely leaves a final fragment of one or two
        lines, which is too little context to retrieve usefully and pollutes
        the eval with chunks nobody could reasonably mark relevant.
        """
        if len(groups) < 2:
            return groups
        last = groups[-1]
        tokens = estimate_tokens(
            text[last[0].char_start : last[-1].char_end], self._config.chars_per_token
        )
        if tokens >= self._config.min_tokens:
            return groups
        return [*groups[:-2], groups[-2] + last]

    def _build_chunk(
        self,
        *,
        document: RawDocument,
        parsed: ParsedWork,
        scene: Scene,
        scene_index: int,
        turns: tuple[Turn, ...],
        part_index: int,
        part_count: int,
    ) -> Chunk:
        start, end = turns[0].char_start, turns[-1].char_end
        text = document.text[start:end]
        speeches = [turn for turn in turns if turn.is_speech]

        if part_count == 1:
            kind = ChunkKind.SCENE
        elif len(turns) == 1 and speeches:
            tokens = estimate_tokens(text, self._config.chars_per_token)
            kind = (
                ChunkKind.OVERSIZED_SPEECH
                if tokens > self._config.max_tokens
                else ChunkKind.SCENE_PART
            )
        else:
            kind = ChunkKind.SCENE_PART

        # Speakers who talk, plus known characters named in entrances here --
        # which is how a character on stage but silent still counts as present.
        present = {turn.speaker for turn in speeches if turn.speaker}
        present.update(characters_in(document.text, (start, end), parsed.speakers))

        return Chunk(
            chunk_id=self._chunk_id(document, scene_index, part_index),
            doc_id=document.doc_id,
            play=document.title,
            work_kind=document.work_kind,
            kind=kind,
            text=text,
            char_start=start,
            char_end=end,
            act=scene.act,
            scene=scene.scene,
            location=scene.location or None,
            characters_present=tuple(sorted(present)),
            # Only a chunk that is exactly one speech carries a speaker.
            speaker=speeches[0].speaker if len(turns) == 1 and speeches else None,
            part_index=part_index,
            part_count=part_count,
            token_estimate=estimate_tokens(text, self._config.chars_per_token),
        )

    # ---------------------------------------------------------------- poems --

    def _poem_chunks(self, document: RawDocument) -> Iterator[Chunk]:
        """Cut a poem on stanza boundaries, claiming no dramatic metadata."""
        budget = self._config.max_tokens
        blocks: list[tuple[int, int]] = []
        cursor = 0
        text = document.text
        for match in _STANZA_BREAK.finditer(text):
            blocks.append((cursor, match.start()))
            cursor = match.end()
        blocks.append((cursor, len(text)))
        blocks = [(s, e) for s, e in blocks if text[s:e].strip()]

        groups: list[tuple[int, int]] = []
        current: tuple[int, int] | None = None
        for start, end in blocks:
            if current is None:
                current = (start, end)
                continue
            merged_tokens = estimate_tokens(text[current[0] : end], self._config.chars_per_token)
            if merged_tokens > budget:
                groups.append(current)
                current = (start, end)
            else:
                current = (current[0], end)
        if current is not None:
            groups.append(current)

        # Same runt rule as for scenes: a trailing scrap -- in practice the
        # "FINIS" marker that closes some poems -- is not worth indexing alone.
        if len(groups) > 1:
            tail_start, tail_end = groups[-1]
            if (
                estimate_tokens(text[tail_start:tail_end], self._config.chars_per_token)
                < self._config.min_tokens
            ):
                groups[-2] = (groups[-2][0], tail_end)
                groups.pop()

        for index, (start, end) in enumerate(groups):
            body = text[start:end]
            yield Chunk(
                chunk_id=self._chunk_id(document, 0, index),
                doc_id=document.doc_id,
                play=document.title,
                work_kind=document.work_kind,
                kind=ChunkKind.POEM_PART,
                text=body,
                char_start=start,
                char_end=end,
                part_index=index,
                part_count=len(groups),
                token_estimate=estimate_tokens(body, self._config.chars_per_token),
            )

    # ------------------------------------------------------------------ ids --

    def _chunk_id(self, document: RawDocument, scene_index: int, part_index: int) -> str:
        """Readable, stable id: ``<play-slug>-s0007-p00``.

        Readable because these end up in the golden set by hand. Stable because
        it is derived from position, not content, so re-running the chunker on
        unchanged input reproduces the same ids and existing golden queries
        keep working.
        """
        slug = slugify(document.title) or document.doc_id
        if len(slug) > _MAX_SLUG_CHARS:
            slug = slug[:_MAX_SLUG_CHARS].rstrip("-")
        return f"{slug}-s{scene_index:04d}-p{part_index:02d}"
