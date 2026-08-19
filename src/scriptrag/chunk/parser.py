"""Parsing a play into acts, scenes and speaker turns.

This is the part of the system where being *approximately* right is worse than
failing. A speaker-detection rule that is slightly wrong does not crash: it
quietly attributes speeches to the wrong character, and the damage only shows
up much later as inexplicably poor retrieval scores. So every rule here is
either confident or it declines, and a work that does not match a known shape
is reported as a parse failure rather than turned into plausible rubbish.

The formats below were derived from the corpus rather than assumed, and a few
of them are counter-intuitive:

* **Front matter cannot be found by casing.** Most plays list their scenes in
  the contents block as mixed-case ``Scene I.``, but *1 Henry VI* switches to
  uppercase ``SCENE I.`` from Act II onward. A real scene heading is instead
  identified by what follows it: dialogue. A contents entry is followed by
  another heading.
* **Cast lists contain cue-shaped lines.** ``DIANA.`` appears as a character
  entry in the *Pericles* cast list, so "contains a speaker cue" is too weak a
  test; a real scene contains several.
* **An act heading is not always adjacent to its first scene.** *Pericles*
  puts a fifty-line Gower chorus between ``ACT I`` and ``SCENE I.``.
* **Not every play opens with an act.** *The Taming of the Shrew* opens with an
  ``INDUCTION``.
* **A cue is not always alone on its line.** Sixteen places in the corpus put
  the cue and the speech on one line, e.g. ``FIRST GAOLER. You shall not...``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from scriptrag.ingest.works import WorkKind
from scriptrag.logging import get_logger

log = get_logger(__name__)

#: Every structural heading in a play. Three kinds, deliberately distinguished:
#:
#: * ``act`` -- sets the current act. ``INDUCTION`` counts, because *The Taming
#:   of the Shrew* opens with one instead of an act.
#: * ``interlude`` -- a prologue or epilogue. These open a section but must
#:   *not* change the current act: the prologue to the mechanicals' play sits
#:   inside Act V of *A Midsummer Night's Dream*, and treating it as an act
#:   heading would relabel every scene after it.
#: * ``scene`` -- an ordinary scene, with its location.
#:
#: ``CHORUS`` is deliberately absent. All thirteen occurrences in the corpus are
#: the speaker cue ``CHORUS.`` -- the Chorus of *Henry V* and *Romeo and Juliet*
#: is a character, not a section. Treating it as a heading split each chorus's
#: speech away from the act heading above it and left behind six-token chunks
#: containing nothing but ``ACT II\nFlourish. Enter Chorus.``
_HEADING = re.compile(
    r"^(?:(?P<act>ACT[ \t]+[IVXLC]+|INDUCTION)[ \t]*\.?"
    r"|(?P<interlude>PROLOGUE|EPILOGUE)[ \t]*\.?"
    r"|SCENE[ \t]+(?P<scene>[IVXLC]+)[ \t]*[.:]?(?P<location>[^\n]*))[ \t]*$",
    re.MULTILINE,
)
#: A speaker cue alone on its line: ``HAMLET.`` / ``FIRST LORD.`` / ``HAMLET:``.
#: The name may not contain a lowercase letter, which is what separates a cue
#: from a stage direction (``Enter Gower.``) or a cast entry
#: (``HAMLET, Prince of Denmark``).
_CUE = re.compile(r"^(?P<name>[A-Z][^a-z\n]{0,40}?)[ \t]*[.:][ \t]*$", re.MULTILINE)
#: The same, but with the speech beginning on the cue's own line.
_INLINE_CUE = re.compile(r"^(?P<name>[A-Z][^a-z\n]{0,40}?)[ \t]*\.[ \t]+(?=\S)", re.MULTILINE)
#: Markers that mean we are still inside front matter, not the play proper.
_FRONT_MATTER = re.compile(r"^(?:Contents|Dramatis Person\w*|Scene[ \t]+[IVXLC]+\.)", re.MULTILINE)
#: Entrances, used to credit non-speaking characters as present.
_ENTRANCE = re.compile(r"^\[?(?:Re-)?[Ee]nter\b[^\n]*$", re.MULTILINE)

#: A scene must hold at least this many cues to be a scene rather than a
#: contents entry or a cast list. Two would admit the Pericles cast list.
_MIN_CUES_PER_SCENE = 3
#: Guards against a runaway name capture producing nonsense metadata.
_MAX_SPEAKER_CHARS = 40


class ParseFailure(str):
    """A human-readable reason a work could not be parsed. Used as a value."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class Turn:
    """One speech, or one run of stage direction between speeches.

    ``speaker`` is ``None`` for stage directions and for any text preceding the
    first cue in a scene. Offsets are into the *work* text, never the scene, so
    a chunk built from turns can always be verified as a verbatim slice.
    """

    speaker: str | None
    char_start: int
    char_end: int

    @property
    def is_speech(self) -> bool:
        return self.speaker is not None


@dataclass(frozen=True, slots=True)
class Scene:
    """One scene: a heading, its offsets, and the turns inside it."""

    act: str | None
    scene: str | None
    location: str
    char_start: int
    char_end: int
    turns: tuple[Turn, ...]

    @property
    def label(self) -> str:
        parts = [p for p in (self.act, self.scene) if p]
        return ", ".join(parts) if parts else "(unlabelled)"


@dataclass(frozen=True, slots=True)
class ParsedWork:
    """The structural parse of one work, successful or not."""

    title: str
    kind: WorkKind
    scenes: tuple[Scene, ...]
    speakers: frozenset[str]
    body_start: int
    body_end: int
    failure: str | None = None

    @property
    def ok(self) -> bool:
        return self.failure is None

    @property
    def n_turns(self) -> int:
        return sum(len(scene.turns) for scene in self.scenes)

    @property
    def n_speeches(self) -> int:
        return sum(1 for scene in self.scenes for turn in scene.turns if turn.is_speech)

    @property
    def acts(self) -> tuple[str, ...]:
        seen: list[str] = []
        for scene in self.scenes:
            if scene.act and scene.act not in seen:
                seen.append(scene.act)
        return tuple(seen)


def _normalise_speaker(raw: str) -> str | None:
    """Clean a captured cue name, or reject it.

    Rejects headings and anything implausible as a character name. Trailing
    punctuation is stripped so ``HAMLET,`` and ``HAMLET`` are one speaker.
    """
    name = raw.strip().strip(",;")
    if not name or len(name) > _MAX_SPEAKER_CHARS:
        return None
    if not any(char.isalpha() for char in name):
        return None
    if re.match(r"^(ACT|SCENE|INDUCTION|PROLOGUE|EPILOGUE)\b", name):
        return None
    return name


def find_body(text: str) -> tuple[int, int] | None:
    """Locate the play proper, skipping contents block and cast list.

    Returns ``(start, end)`` offsets, or ``None`` when no scene containing
    dialogue can be found -- which is how a poem, or an unrecognised format,
    reports itself.

    A heading is judged by its contents, not its appearance: a *scene* heading
    is one followed by several speaker cues before the next heading, and an
    *act* heading is one that governs such a scene with no front matter in
    between. Both halves are needed. Without the first, contents entries look
    like scenes; without the second, the last contents act heading claims the
    whole body, because nothing else separates it from the real text.
    """
    headings = list(_HEADING.finditer(text))
    if not headings:
        return None
    spans = [
        (h, headings[i + 1].start() if i + 1 < len(headings) else len(text))
        for i, h in enumerate(headings)
    ]

    real_scenes = {
        i
        for i, (heading, end) in enumerate(spans)
        if heading.group("scene") is not None
        and len(_CUE.findall(text, heading.end(), end)) >= _MIN_CUES_PER_SCENE
    }
    if not real_scenes:
        return None

    real_acts: set[int] = set()
    for i, (heading, _) in enumerate(spans):
        if heading.group("act") is None:
            continue
        for j in range(i + 1, len(spans)):
            if spans[j][0].group("act") is not None:
                break  # next act reached without a real scene
            if j in real_scenes:
                if not _FRONT_MATTER.search(text, heading.end(), spans[j][0].start()):
                    real_acts.add(i)
                break

    start = min(spans[i][0].start() for i in real_scenes | real_acts)
    # The body runs to the end of the work. Trailing matter is not a concern
    # here: each document holds exactly one work, which the container splitter
    # guarantees and the corpus round-trip test asserts. Stopping at the last
    # scene heading instead would discard a closing chorus or epilogue.
    return start, len(text)


def _split_turns(text: str, start: int, end: int) -> tuple[Turn, ...]:
    """Split one scene's span into speeches and stage directions.

    Every offset in the result is into ``text``, and the turns tile the span
    exactly -- no gaps, no overlaps -- so any contiguous run of them can be
    sliced straight out of the work.
    """
    cues: list[tuple[int, int, str]] = []
    for match in _CUE.finditer(text, start, end):
        if (speaker := _normalise_speaker(match.group("name"))) is not None:
            cues.append((match.start(), match.end(), speaker))
    for match in _INLINE_CUE.finditer(text, start, end):
        if any(existing_start == match.start() for existing_start, _, _ in cues):
            continue
        if (speaker := _normalise_speaker(match.group("name"))) is not None:
            cues.append((match.start(), match.end(), speaker))
    cues.sort()

    if not cues:
        return (Turn(None, start, end),) if text[start:end].strip() else ()

    turns: list[Turn] = []
    # Everything before the first cue is the scene heading and its opening
    # stage direction; it belongs to the scene but has no speaker.
    if text[start : cues[0][0]].strip():
        turns.append(Turn(None, start, cues[0][0]))
    for index, (cue_start, _, speaker) in enumerate(cues):
        turn_end = cues[index + 1][0] if index + 1 < len(cues) else end
        turns.append(Turn(speaker, cue_start, turn_end))
    return tuple(turns)


def _merge_speechless(scenes: list[Scene]) -> list[Scene]:
    """Fold a section containing no speech into the one that follows it.

        A section with only a stage direction in it is not independently
        retrievable -- ``ACT II
    Flourish. Enter Chorus.`` is not an answer to any
        question -- and leaving it standing produces near-empty chunks that only
        dilute the index. Merging forward keeps the direction attached to the
        speech it introduces, which is where a reader would expect to find it.

        A trailing speechless section has nothing to merge forward into, so it
        joins its predecessor instead.
    """
    if not scenes:
        return scenes

    merged: list[Scene] = []
    pending: list[Scene] = []
    for scene in scenes:
        if not any(turn.is_speech for turn in scene.turns):
            pending.append(scene)
            continue
        if pending:
            head = pending[0]
            scene = Scene(
                # The act heading lives in the earlier section; the scene label
                # and location belong to the one carrying the dialogue.
                act=head.act or scene.act,
                scene=scene.scene,
                location=scene.location,
                char_start=head.char_start,
                char_end=scene.char_end,
                turns=tuple(t for p in pending for t in p.turns) + scene.turns,
            )
            pending = []
        merged.append(scene)

    if pending and merged:
        tail = merged[-1]
        merged[-1] = Scene(
            act=tail.act,
            scene=tail.scene,
            location=tail.location,
            char_start=tail.char_start,
            char_end=pending[-1].char_end,
            turns=tail.turns + tuple(t for p in pending for t in p.turns),
        )
    elif pending:
        merged.extend(pending)
    return merged


def parse_work(text: str, *, title: str, kind: WorkKind) -> ParsedWork:
    """Parse one work into scenes and turns.

    A poem is returned unparsed but successful: it has no act, scene or speaker
    structure to find, and pretending otherwise would put fabricated metadata
    on its chunks. Only a *play* that cannot be parsed is a failure.
    """
    empty = ParsedWork(title, kind, (), frozenset(), 0, len(text))

    if kind is WorkKind.POEM:
        return empty

    body = find_body(text)
    if body is None:
        return ParsedWork(
            title,
            kind,
            (),
            frozenset(),
            0,
            len(text),
            failure="no scene containing dialogue was found",
        )
    body_start, body_end = body

    headings = list(_HEADING.finditer(text, body_start, body_end))
    current_act: str | None = None
    scenes: list[Scene] = []
    speakers: set[str] = set()

    if not any(h.group("scene") is not None for h in headings):
        return ParsedWork(
            title,
            kind,
            (),
            frozenset(),
            body_start,
            body_end,
            failure="body located but it contains no scene headings",
        )

    # Every heading opens a section, not just SCENE headings. Content sitting
    # between an act heading and its first scene would otherwise be dropped on
    # the floor -- which silently lost all of Gower's choruses in *Pericles*
    # (~21,600 characters) and the whole play-within-a-play in *A Midsummer
    # Night's Dream* (~13,900), because both sit under a non-scene heading.
    for position, heading in enumerate(headings):
        if (act := heading.group("act")) is not None:
            current_act = " ".join(act.split())

        section_end = headings[position + 1].start() if position + 1 < len(headings) else body_end
        # A bare act heading with its scene directly beneath carries no content
        # of its own and must not become a chunk saying only "ACT I".
        heading_line_end = text.find("\n", heading.start())
        content_start = section_end if heading_line_end == -1 else heading_line_end
        if not text[content_start:section_end].strip():
            continue

        turns = _split_turns(text, heading.start(), section_end)
        speakers.update(turn.speaker for turn in turns if turn.speaker)
        scenes.append(
            Scene(
                act=current_act,
                # A chorus or prologue is labelled by its own heading; a run of
                # text under a bare act heading has no scene label to claim.
                scene=(
                    f"SCENE {heading.group('scene')}"
                    if heading.group("scene") is not None
                    else (heading.group("interlude") or None)
                ),
                location=(heading.group("location") or "").strip(" .:"),
                char_start=heading.start(),
                char_end=section_end,
                turns=turns,
            )
        )

    scenes = _merge_speechless(scenes)

    if not any(scene.turns for scene in scenes):
        return ParsedWork(
            title,
            kind,
            (),
            frozenset(),
            body_start,
            body_end,
            failure="scenes were found but none contained dialogue",
        )

    return ParsedWork(
        title=title,
        kind=kind,
        scenes=tuple(scenes),
        speakers=frozenset(speakers),
        body_start=body_start,
        body_end=body_end,
    )


def characters_in(text: str, span: tuple[int, int], known: frozenset[str]) -> tuple[str, ...]:
    """Characters credited as present in ``span``.

    Speakers within the span, plus any *known* character named in an entrance
    direction there -- which is how a character who is on stage but silent gets
    counted. Matching is restricted to the play's own speaker set so that
    ordinary prose can never invent a character.
    """
    start, end = span
    present: set[str] = set()
    for match in _ENTRANCE.finditer(text, start, end):
        line = match.group(0).upper()
        present.update(name for name in known if name in line)
    return tuple(sorted(present))
