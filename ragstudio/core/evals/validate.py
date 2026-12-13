"""Finding an evidence quote in a document's raw text: quotes are verbatim, never edited or translated.

A generator copies quotes from the cleaned text it was shown, so a quote and
the raw text differ in ways that are not edits: line breaks and runs of
spaces, words hyphenated across a line break, typographic quotes and dashes,
ligatures, composed or decomposed diacritics, letter case, Symbol-font
characters (see `text.SYMBOL_FONT`). Both sides are
reduced to a matching form that drops exactly those differences, and every
matching character remembers the raw position it came from. Anything else, an
ellipsis for skipped words, a changed word, a translation, does not match, and
the question is rejected.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from ..text import SYMBOL_FONT

MIN_QUOTE = 15        # matching characters; shorter quotes match too much by chance
MAX_QUOTE = 1200      # evidence is a passage, not a section

_HYPHENS = "-­‐‑‒–—−￾"
_QUOTES = {"“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
           "‘": "'", "’": "'", "‚": "'", "‹": "'", "›": "'", "`": "'"}
# A hyphen at a line end, with the whitespace around the break: a word split by the layout.
_LINE_HYPHEN = re.compile(f"[{_HYPHENS}][ \\t]*[\\r\\n\\f]\\s*")


@dataclass(frozen=True)
class Matchable:
    """A text in matching form; `positions[i]` is the source position of character i."""
    text: str
    positions: list[int] = field(repr=False)

    def span(self, start: int, end: int) -> tuple[int, int]:
        """The source span behind matching characters [start, end)."""
        return self.positions[start], self.positions[end - 1] + 1


def matchable(source: str) -> Matchable:
    """`source` without the differences a faithful copy may have (see the module docstring)."""
    skip = set()
    for match in _LINE_HYPHEN.finditer(source):
        skip.update(range(match.start(), match.end()))
    chars, positions = [], []
    space = False
    for position, char in enumerate(source):
        if position in skip or char in _HYPHENS:
            continue
        if char.isspace():
            space = bool(chars)          # never a leading space
            continue
        char = SYMBOL_FONT.get(ord(char), char)     # the cleaned text a quote comes from decodes them
        char = _QUOTES.get(char, char)
        decomposed = unicodedata.normalize("NFKD", char).casefold()
        if not decomposed:
            continue
        if space:
            chars.append(" ")
            positions.append(position)
            space = False
        for piece in decomposed:
            chars.append(piece)
            positions.append(position)
    return Matchable("".join(chars), positions)


def locate(document: Matchable, quote: str) -> tuple[int, int] | str:
    """The raw span of `quote` in a document, or why it cannot be evidence:
    `quote_too_short`, `quote_too_long` or `quote_not_found`.

    A quote found more than once takes its first occurrence.
    """
    wanted = matchable(quote).text
    if len(wanted) < MIN_QUOTE:
        return "quote_too_short"
    if len(wanted) > MAX_QUOTE:
        return "quote_too_long"
    found = document.text.find(wanted)
    if found < 0:
        return "quote_not_found"
    return document.span(found, found + len(wanted))
