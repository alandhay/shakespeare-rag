"""Tests for splitting a multi-work container into individual works."""

from __future__ import annotations

from scriptrag.ingest.works import (
    WorkKind,
    classify,
    leading_title,
    looks_like_title,
    split_container,
)


def make_play(title: str, acts: int = 3) -> str:
    """A minimal but structurally honest play body."""
    lines = [title]
    for act in range(1, acts + 1):
        lines.append(f"\nACT {'I' * act}\n")
        lines.append("SCENE I. A hall in the castle.\n")
        lines.append("FIRST LORD.\nWhat news, my liege?\n")
        lines.append("SECOND LORD.\nNone that I would repeat.\n")
    return "\n".join(lines)


def make_poem(title: str) -> str:
    return (
        f"{title}\n\n    1\n\n"
        "From fairest creatures we desire increase,\n"
        "That thereby beauty's rose might never die,\n"
    )


def make_container(titles: list[str], bodies: list[str]) -> str:
    toc = "The Complete Works\nby Somebody\nContents\n" + "\n".join(titles)
    return toc + "\n" + "\n\n".join(bodies)


TITLES = ["THE TRAGEDY OF ALPHA", "BETA; OR, WHAT YOU WILL", "THE SONNETS"]


class TestLooksLikeTitle:
    def test_accepts_uppercase_titles(self) -> None:
        assert looks_like_title("THE TRAGEDY OF HAMLET, PRINCE OF DENMARK") is True
        assert looks_like_title("TWELFTH NIGHT; OR, WHAT YOU WILL") is True
        # Gutenberg uses a curly apostrophe, which has no case of its own.
        assert looks_like_title("ALL’S WELL THAT ENDS WELL") is True

    def test_rejects_mixed_case_and_noise(self) -> None:
        assert looks_like_title("Scene I. A room in the Castle") is False
        assert looks_like_title("") is False
        assert looks_like_title("   ") is False
        assert looks_like_title("1994") is False  # no letters
        assert looks_like_title("A" * 200) is False  # implausibly long


class TestClassify:
    def test_play_has_act_headings(self) -> None:
        assert classify(make_play("THE TRAGEDY OF ALPHA")) is WorkKind.PLAY

    def test_poem_has_none(self) -> None:
        assert classify(make_poem("THE SONNETS")) is WorkKind.POEM

    def test_single_act_mention_is_not_enough(self) -> None:
        # Guards against a stray "ACT I" in prose promoting a poem to a play.
        assert classify("VENUS AND ADONIS\n\nACT I\n\nsome verse\n") is WorkKind.POEM


class TestSplitContainer:
    def _container(self) -> str:
        bodies = [
            make_play(TITLES[0]),
            make_play(TITLES[1]),
            make_poem(TITLES[2]),
        ]
        return make_container(TITLES, bodies)

    def test_finds_every_work(self) -> None:
        report = split_container(self._container(), fallback_title="whole")
        assert report.was_container is True
        assert [w.title for w in report.works] == TITLES
        assert report.missing_titles == []
        assert report.coverage == 1.0

    def test_classifies_plays_and_poems(self) -> None:
        report = split_container(self._container(), fallback_title="whole")
        kinds = {w.title: w.kind for w in report.works}
        assert kinds[TITLES[0]] is WorkKind.PLAY
        assert kinds[TITLES[1]] is WorkKind.PLAY
        assert kinds[TITLES[2]] is WorkKind.POEM

    def test_work_text_starts_at_its_own_title(self) -> None:
        report = split_container(self._container(), fallback_title="whole")
        for work in report.works:
            assert work.text.startswith(work.title)

    def test_works_do_not_bleed_into_each_other(self) -> None:
        report = split_container(self._container(), fallback_title="whole")
        first = report.works[0]
        assert TITLES[1] not in first.text
        assert TITLES[2] not in first.text

    def test_offsets_are_contiguous_and_in_order(self) -> None:
        text = self._container()
        report = split_container(text, fallback_title="whole")
        starts = [w.char_start for w in report.works]
        assert starts == sorted(starts)
        for work in report.works:
            assert text[work.char_start : work.char_end].strip() == work.text
        assert report.works[-1].char_end == len(text)

    def test_toc_does_not_leak_into_the_first_work(self) -> None:
        report = split_container(self._container(), fallback_title="whole")
        assert "Contents" not in report.works[0].text

    def test_ordinals_are_sequential(self) -> None:
        report = split_container(self._container(), fallback_title="whole")
        assert [w.ordinal for w in report.works] == [0, 1, 2]


class TestSplitContainerFailureHandling:
    def test_title_promised_but_absent_is_reported_not_silently_dropped(self) -> None:
        titles = [*TITLES, "THE LOST PLAY"]
        bodies = [make_play(TITLES[0]), make_play(TITLES[1]), make_poem(TITLES[2])]
        report = split_container(make_container(titles, bodies), fallback_title="whole")

        assert report.missing_titles == ["THE LOST PLAY"]
        assert len(report.works) == 3
        assert report.coverage == 0.75

    def test_single_work_file_passes_through_whole(self) -> None:
        text = make_play("A SINGLE PLAY")
        # Title comes from the work's own heading, not the filename.
        report = split_container(text, fallback_title="a-single-play")

        assert report.was_container is False
        assert len(report.works) == 1
        assert report.works[0].title == "A SINGLE PLAY"
        assert report.works[0].text == text
        assert report.works[0].char_end == len(text)

    def test_file_with_a_contents_heading_but_too_few_works_is_not_a_container(self) -> None:
        # A single play's own scene list must not be mistaken for a master TOC.
        text = "HAMLET\nContents\nACT I\nACT II\n\n" + make_play("HAMLET")
        report = split_container(text, fallback_title="hamlet")
        assert report.was_container is False
        assert len(report.works) == 1

    def test_no_contents_heading_at_all(self) -> None:
        report = split_container("Just some prose with no structure.", fallback_title="prose")
        assert report.was_container is False
        assert report.toc_titles == []

    def test_title_mentioned_mid_line_does_not_match(self) -> None:
        """A title inside a sentence must not be taken for a work heading."""
        bodies = [
            make_play(TITLES[0]) + f"\nHe spoke of {TITLES[1]} at length.\n",
            make_play(TITLES[1]),
            make_poem(TITLES[2]),
        ]
        report = split_container(make_container(TITLES, bodies), fallback_title="whole")
        assert len(report.works) == 3
        # The real heading, not the mid-sentence mention, bounds the first work.
        assert f"He spoke of {TITLES[1]} at length." in report.works[0].text

    def test_empty_input(self) -> None:
        report = split_container("", fallback_title="empty")
        assert report.was_container is False
        assert report.works[0].text == ""


class TestLeadingTitle:
    """A single-work file names itself; the filename is only a last resort."""

    def test_reads_the_title_from_the_first_line(self) -> None:
        assert leading_title(make_play("THE TRAGEDY OF ALPHA")) == "THE TRAGEDY OF ALPHA"

    def test_tolerates_leading_blank_lines(self) -> None:
        assert leading_title("\n\n\nTHE TEMPEST\n\nACT I\n") == "THE TEMPEST"

    def test_returns_none_when_the_first_line_is_not_a_title(self) -> None:
        assert leading_title("Once upon a time\nTHE TEMPEST\n") is None

    def test_returns_none_for_empty_text(self) -> None:
        assert leading_title("") is None

    def test_does_not_mistake_a_later_speaker_cue_for_a_title(self) -> None:
        # HAMLET. is uppercase too, but it is not near the top of the file.
        assert leading_title("a\nb\nc\nd\nHAMLET.\n") is None


class TestSingleWorkTitleRecovery:
    """Round-trip guard for the exported per-work files."""

    def test_exported_work_recovers_its_real_title(self) -> None:
        text = make_play("THE TRAGEDY OF HAMLET, PRINCE OF DENMARK")
        report = split_container(
            text, fallback_title="07-the-tragedy-of-hamlet-prince-of-denmark"
        )
        assert report.works[0].title == "THE TRAGEDY OF HAMLET, PRINCE OF DENMARK"

    def test_falls_back_to_the_filename_when_there_is_no_heading(self) -> None:
        report = split_container("some prose\nwith no heading\n", fallback_title="mystery")
        assert report.works[0].title == "mystery"


class TestHeadingVersusLineMatching:
    """Regression tests for the Richard II mis-split.

    The container's table of contents lists ``KING RICHARD THE SECOND``. The
    body heading reads ``THE LIFE AND DEATH OF KING RICHARD THE SECOND``, and
    the first entry of that play's cast list is the character ``KING RICHARD
    THE SECOND`` -- an exact whole-line match well past the real heading.
    Matching lines rather than headings handed the intervening front matter to
    the previous play and still reported the work as successfully located.
    """

    def _container_with_ceremonial_title(self) -> tuple[list[str], str]:
        titles = ["THE TRAGEDY OF ALPHA", "BETA THE SECOND", "GAMMA"]
        bodies = [
            make_play(TITLES[0]).replace(TITLES[0], "THE TRAGEDY OF ALPHA"),
            # Longer body heading, then front matter, then the cast list whose
            # first entry is an exact match for the table-of-contents title.
            (
                "THE LIFE AND DEATH OF BETA THE SECOND\n"
                "Contents\n"
                "ACT I\n"
                "Scene I. Somewhere\n"
                "Dramatis Personae\n"
                "BETA THE SECOND\n"
                "A LORD\n"
                "\n"
            )
            + make_play("BETA THE SECOND", acts=3).split("\n", 1)[1],
            make_play("GAMMA"),
        ]
        return titles, make_container(titles, bodies)

    def test_ceremonial_heading_is_preferred_over_a_cast_list_entry(self) -> None:
        _, text = self._container_with_ceremonial_title()
        report = split_container(text, fallback_title="whole")

        beta = next(w for w in report.works if "BETA THE SECOND" in w.title)
        assert beta.text.startswith("THE LIFE AND DEATH OF BETA THE SECOND")

    def test_front_matter_is_not_leaked_to_the_previous_work(self) -> None:
        _, text = self._container_with_ceremonial_title()
        report = split_container(text, fallback_title="whole")

        alpha = next(w for w in report.works if w.title == "THE TRAGEDY OF ALPHA")
        assert "THE LIFE AND DEATH OF BETA THE SECOND" not in alpha.text
        assert "Dramatis Personae" not in alpha.text

    def test_no_work_carries_a_stray_contents_block(self) -> None:
        """The signature of a boundary landing in the wrong place."""
        _, text = self._container_with_ceremonial_title()
        report = split_container(text, fallback_title="whole")

        for work in report.works:
            stray = [
                i for i, line in enumerate(work.text.splitlines())
                if line.strip() == "Contents" and i > 2
            ]
            assert stray == [], f"{work.title} contains a stray Contents block"

    def test_a_play_located_without_front_matter_is_flagged_weak(self) -> None:
        titles = ["THE TRAGEDY OF ALPHA", "BETA; OR, WHAT YOU WILL", "GAMMA"]
        bodies = [make_play(t) for t in titles]
        report = split_container(make_container(titles, bodies), fallback_title="whole")
        # None of these synthetic plays carry a Contents/Dramatis block.
        assert set(report.weak_matches) == set(titles)

    def test_poems_are_never_flagged_weak(self) -> None:
        """A poem has no cast list; the absence of one is not suspicious."""
        titles = ["THE TRAGEDY OF ALPHA", "BETA; OR, WHAT YOU WILL", "THE SONNETS"]
        bodies = [make_play(titles[0]), make_play(titles[1]), make_poem(titles[2])]
        report = split_container(make_container(titles, bodies), fallback_title="whole")
        assert "THE SONNETS" not in report.weak_matches
