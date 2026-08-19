"""Turning raw bytes into text we are willing to chunk.

Three separable concerns, each individually testable:

1. deciding a payload is not text at all,
2. decoding it,
3. removing the wrapper Project Gutenberg puts around every file.

Step 3 matters more than it looks. Gutenberg boilerplate is ~20KB of licence
prose per file; left in, it is chunked and embedded alongside dialogue and shows
up as a confident nearest neighbour for any query about rights or permissions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from scriptrag.logging import get_logger

log = get_logger(__name__)

# Gutenberg has used several spellings of these markers over the years.
_START_MARKER = re.compile(
    r"^\*\*\*\s*START OF (?:TH(?:E|IS)\s+)?PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_END_MARKER = re.compile(
    r"^\*\*\*\s*END OF (?:TH(?:E|IS)\s+)?PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
#: Some older files only carry the trailing "small print" section.
_SMALL_PRINT = re.compile(
    r"^\s*\*+\s*END OF THE PROJECT GUTENBERG.*$", re.IGNORECASE | re.MULTILINE
)

_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\ufeff]")
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)
_EXCESS_BLANKS = re.compile(r"\n{4,}")


class UndecodableError(ValueError):
    """Raised when a payload is binary, or none of the configured encodings fit."""


@dataclass(frozen=True, slots=True)
class CleanedText:
    text: str
    encoding: str
    boilerplate_stripped: bool


def looks_binary(data: bytes, sample_size: int = 8192) -> bool:
    """Heuristic binary sniff.

    Necessary because ``latin-1`` decodes *any* byte sequence without error, so
    a PDF or an image accidentally dropped in the bucket would otherwise sail
    through decoding and be indexed as mojibake. A NUL byte, or more than 10%
    non-text bytes in the leading sample, is treated as binary.
    """
    if not data:
        return False
    sample = data[:sample_size]
    if b"\x00" in sample:
        return True
    text_bytes = bytes(range(0x20, 0x7F)) + b"\n\r\t\f\b"
    non_text = sum(1 for byte in sample if byte not in text_bytes and byte < 0x80)
    return non_text / len(sample) > 0.10


def decode(data: bytes, encodings: tuple[str, ...]) -> tuple[str, str]:
    """Decode ``data`` using the first encoding that works.

    Returns ``(text, encoding_used)``. Raises :class:`UndecodableError` if the
    payload sniffs as binary or every encoding fails.
    """
    if looks_binary(data):
        msg = "payload appears to be binary, not text"
        raise UndecodableError(msg)
    for encoding in encodings:
        try:
            return data.decode(encoding), encoding
        except (UnicodeDecodeError, LookupError):
            continue
    msg = f"none of {encodings} could decode the payload"
    raise UndecodableError(msg)


def strip_gutenberg_boilerplate(text: str) -> tuple[str, bool]:
    """Remove Gutenberg's header/footer. Returns ``(text, was_stripped)``.

    Conservative by design: if the markers are absent or in an implausible
    order, the text is returned untouched rather than guessed at. A file that is
    not from Gutenberg must pass through unharmed.
    """
    stripped = False
    start = 0
    end = len(text)

    if match := _START_MARKER.search(text):
        start = match.end()
        stripped = True

    end_match = _END_MARKER.search(text, start) or _SMALL_PRINT.search(text, start)
    if end_match and end_match.start() > start:
        end = end_match.start()
        stripped = True

    if not stripped:
        return text, False
    return text[start:end].strip("\n"), True


def normalise_whitespace(text: str) -> str:
    """Canonicalise line endings and squeeze runs of blank lines.

    Blank-line runs are capped at three rather than one: the chunker uses blank
    lines as a structural signal, so flattening them all would destroy
    information, but Gutenberg files contain runs of a dozen or more.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ZERO_WIDTH.sub("", text)
    text = _TRAILING_SPACE.sub("", text)
    return _EXCESS_BLANKS.sub("\n\n\n", text)


def clean(
    data: bytes,
    *,
    encodings: tuple[str, ...],
    strip_boilerplate: bool = True,
    normalise: bool = True,
) -> CleanedText:
    """Full bytes-to-text pipeline. Raises :class:`UndecodableError` on binary input."""
    text, encoding = decode(data, encodings)
    boilerplate_stripped = False
    if strip_boilerplate:
        text, boilerplate_stripped = strip_gutenberg_boilerplate(text)
    if normalise:
        text = normalise_whitespace(text)
    return CleanedText(
        text=text.strip(), encoding=encoding, boilerplate_stripped=boilerplate_stripped
    )
