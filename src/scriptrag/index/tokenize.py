"""The analysis chain: text in, BM25 terms out.

Index and query must tokenise identically or lexical retrieval silently
degrades -- a query token that can never match an indexed token simply
contributes nothing, with no error anywhere. So both sides call this one
function, and the tests assert the round trip on the corpus's own quirks.

Three decisions worth stating, since all three could reasonably go the other
way:

**Curly apostrophes are folded to ASCII.** Gutenberg sets every apostrophe as
U+2019, so ``beauty's`` typed by a user would otherwise never match ``beauty's``
in the text. This alone would break a large share of lexical queries.

**No stemming.** ``rank_bm25`` ships none, and adding a stemmer means adding a
dependency whose behaviour on Early Modern English (``doth``, ``hath``,
``giv'n``) is not obviously right. Exact-ish matching is also what the lexical
half of the evaluation is meant to measure; stemming would blur the very
distinction between the lexical and semantic arms that the project exists to
quantify.

**No stopword removal.** BM25's IDF term already discounts common words, and
removing them would damage the short quoted phrases that lexical queries are
made of -- "the quality of mercy" is four stopwords and one content word.
"""

from __future__ import annotations

import re
import unicodedata

#: Split on anything that is not a letter, digit or intra-word apostrophe.
_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
#: Typographic characters Gutenberg uses that a user will not type.
_FOLD = str.maketrans(
    {
        "\u2019": "'",  # right single quotation mark
        "\u2018": "'",  # left single quotation mark
        "\u201c": '"',
        "\u201d": '"',
        "\u2014": " ",  # em dash, used unspaced as a word separator
        "\u2013": " ",  # en dash
        "\u00e6": "ae",
        "\u0153": "oe",
    }
)


def normalise(text: str) -> str:
    """Fold typographic characters and accents to their ASCII equivalents."""
    folded = text.translate(_FOLD)
    # NFKD then dropping combining marks turns "Personæ"/"o'ercharg'd" style
    # accented forms into something a user typing plain ASCII can match.
    decomposed = unicodedata.normalize("NFKD", folded)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    """Lowercase tokens for BM25. Used for both indexing and querying."""
    return _TOKEN.findall(normalise(text).lower())
