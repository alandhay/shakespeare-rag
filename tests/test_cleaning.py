from __future__ import annotations

import pytest

from scriptrag.ingest.cleaning import (
    UndecodableError,
    clean,
    decode,
    looks_binary,
    normalise_whitespace,
    strip_gutenberg_boilerplate,
)

ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


class TestLooksBinary:
    def test_plain_text_is_not_binary(self) -> None:
        assert looks_binary(b"HAMLET. To be, or not to be.\n") is False

    def test_nul_byte_is_binary(self) -> None:
        assert looks_binary(b"PK\x03\x04\x00\x00stuff") is True

    def test_empty_is_not_binary(self) -> None:
        assert looks_binary(b"") is False

    def test_high_control_byte_ratio_is_binary(self) -> None:
        assert looks_binary(bytes(range(1, 0x20)) * 40) is True

    def test_accented_latin1_text_is_not_binary(self) -> None:
        # High bytes alone must not trip the sniffer, or every cp1252 file dies.
        assert looks_binary("Voilà, c'est fini. ".encode("cp1252") * 50) is False


class TestDecode:
    def test_prefers_first_working_encoding(self) -> None:
        text, encoding = decode(b"plain", ENCODINGS)
        assert (text, encoding) == ("plain", "utf-8-sig")

    def test_strips_bom(self) -> None:
        text, _ = decode(b"\xef\xbb\xbfHAMLET.", ENCODINGS)
        assert text == "HAMLET."

    def test_falls_back_for_non_utf8_bytes(self) -> None:
        text, encoding = decode("Voilà".encode("cp1252"), ENCODINGS)
        assert text == "Voilà"
        assert encoding == "cp1252"

    def test_binary_raises(self) -> None:
        with pytest.raises(UndecodableError, match="binary"):
            decode(b"\x00\x01\x02\x03" * 100, ENCODINGS)

    def test_no_viable_encoding_raises(self) -> None:
        with pytest.raises(UndecodableError, match="could decode"):
            decode("Voilà".encode("cp1252"), ("utf-8",))


class TestStripBoilerplate:
    HEADER = "The Project Gutenberg eBook of Hamlet\nlicence blah blah\n"
    BODY = "ACT I\nSCENE I.\n\nHAMLET. Words, words, words."
    FOOTER = "\nEnd of Project Gutenberg's Hamlet\nlicence terms follow\n"

    def test_removes_header_and_footer(self) -> None:
        raw = (
            f"{self.HEADER}"
            "*** START OF THE PROJECT GUTENBERG EBOOK HAMLET ***\n"
            f"{self.BODY}\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK HAMLET ***\n"
            f"{self.FOOTER}"
        )
        text, stripped = strip_gutenberg_boilerplate(raw)
        assert stripped is True
        assert text.strip() == self.BODY
        assert "licence" not in text

    def test_handles_this_spelling_variant(self) -> None:
        raw = (
            "*** START OF THIS PROJECT GUTENBERG EBOOK MACBETH ***\n"
            f"{self.BODY}\n"
            "*** END OF THIS PROJECT GUTENBERG EBOOK MACBETH ***\n"
        )
        text, stripped = strip_gutenberg_boilerplate(raw)
        assert stripped is True
        assert text.strip() == self.BODY

    def test_non_gutenberg_text_passes_through_untouched(self) -> None:
        text, stripped = strip_gutenberg_boilerplate(self.BODY)
        assert stripped is False
        assert text == self.BODY

    def test_header_only_still_strips(self) -> None:
        raw = f"{self.HEADER}*** START OF THE PROJECT GUTENBERG EBOOK X ***\n{self.BODY}"
        text, stripped = strip_gutenberg_boilerplate(raw)
        assert stripped is True
        assert text.strip() == self.BODY

    def test_end_marker_before_start_is_ignored(self) -> None:
        # Defensive: a mangled file must not produce an inverted slice.
        raw = (
            "*** END OF THE PROJECT GUTENBERG EBOOK X ***\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"
            f"{self.BODY}"
        )
        text, stripped = strip_gutenberg_boilerplate(raw)
        assert stripped is True
        assert self.BODY in text


class TestNormaliseWhitespace:
    def test_converts_crlf(self) -> None:
        assert normalise_whitespace("a\r\nb\rc") == "a\nb\nc"

    def test_caps_blank_line_runs_at_three(self) -> None:
        assert normalise_whitespace("a\n\n\n\n\n\nb") == "a\n\n\nb"

    def test_preserves_double_blank_lines(self) -> None:
        # The chunker leans on blank lines; two must survive intact.
        assert normalise_whitespace("a\n\nb") == "a\n\nb"

    def test_strips_trailing_spaces_and_zero_width(self) -> None:
        assert normalise_whitespace("a   \n\u200bb\t\n") == "a\nb\n"


class TestClean:
    def test_end_to_end(self) -> None:
        raw = (
            b"junk\r\n"
            b"*** START OF THE PROJECT GUTENBERG EBOOK HAMLET ***\r\n"
            b"\r\n\r\n\r\n\r\n"
            b"HAMLET.  \r\n"
            b"*** END OF THE PROJECT GUTENBERG EBOOK HAMLET ***\r\n"
        )
        result = clean(raw, encodings=ENCODINGS)
        assert result.text == "HAMLET."
        assert result.boilerplate_stripped is True
        assert result.encoding == "utf-8-sig"

    def test_stripping_can_be_disabled(self) -> None:
        raw = b"*** START OF THE PROJECT GUTENBERG EBOOK X ***\nBODY"
        result = clean(raw, encodings=ENCODINGS, strip_boilerplate=False)
        assert "START OF THE PROJECT GUTENBERG" in result.text
        assert result.boilerplate_stripped is False
