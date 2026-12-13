"""Cutting a document's cleaned text into chunks.

Chunks are cut from the derived (cleaned) text and carry the raw span behind
them, so whether a chunk holds a piece of evidence stays a question of span
overlap, whatever the parsing settings were.

Every strategy but `fixed` works the same way:

1. split the text into *pieces* no longer than the target size, at the best
   boundaries the strategy knows: paragraph ends first, then sentence ends,
   then line ends, then spaces, and only as a last resort mid-word;
2. *pack* neighbouring pieces into chunks greedily up to the size, and start
   the next chunk far enough back to repeat about `overlap` characters;
3. fold chunks shorter than `min_size` into a neighbour.

`paragraph` packs within one paragraph only, so each chunk is one paragraph or
a part of one; `heading` packs within one section only, so no chunk spans two
headings; `semantic` packs within one topic only, its cuts (`breaks`) found by
embedding the sentences (core/semantic.py). Sizes here are characters; the caller converts tokens to characters
with the document's chars-per-token ratio (core/tokens.py).
"""

import re
from bisect import bisect_right
from dataclasses import dataclass

STRATEGIES = ("fixed", "recursive", "sentence", "paragraph", "heading", "semantic")
UNITS = ("chars", "tokens")

# Limits for the size in characters, after converting from tokens.
MIN_SIZE_CHARS = 20
MAX_SIZE_CHARS = 40_000


class ChunkingError(Exception):
    """Parameters that cannot be chunked with. `code` is translated by the frontend."""

    def __init__(self, code: str, **params):
        super().__init__(code)
        self.code = code
        self.params = params


@dataclass(frozen=True)
class Params:
    strategy: str = "recursive"
    size: int = 512           # in `unit`
    overlap: int = 64         # in `unit`
    min_size: int = 64        # in `unit`
    unit: str = "tokens"
    prepend_title: bool = False
    prepend_heading: bool = False
    breakpoint: int = 90      # semantic: cut where the topic shift is above this percentile

    def in_chars(self, chars_per_token: float) -> tuple[int, int, int]:
        """(size, overlap, min_size) in characters. Raises ChunkingError."""
        if self.strategy not in STRATEGIES:
            raise ChunkingError("unknown_strategy", strategy=self.strategy)
        if self.unit not in UNITS:
            raise ChunkingError("unknown_unit", unit=self.unit)
        factor = chars_per_token if self.unit == "tokens" else 1.0
        size, overlap, min_size = (round(value * factor) for value in (self.size, self.overlap, self.min_size))
        if not MIN_SIZE_CHARS <= size <= MAX_SIZE_CHARS:
            raise ChunkingError("size_out_of_range")
        # The limits on overlap and min_size hold in the unit they were given in; converted,
        # rounding could push a valid "half the size" just past half, so they are capped there.
        if not 0 <= self.overlap <= self.size / 2:
            raise ChunkingError("overlap_out_of_range")
        if not 0 <= self.min_size <= self.size / 2:
            raise ChunkingError("min_size_out_of_range")
        return size, min(overlap, size // 2), min(min_size, size // 2)


@dataclass(frozen=True)
class Heading:
    start: int                # the heading line in the derived text
    end: int
    text: str


@dataclass(frozen=True)
class Chunk:
    start: int                # [start, end) in the derived text
    end: int
    heading: str | None       # the section it starts in, if any


# Boundaries -----------------------------------------------------------------
# Each finder returns the positions in [a, b) where a new piece may start.

_PARAGRAPH = re.compile(r"\n[ \t]*\n\s*")
_LINE = re.compile(r"\n\s*")
_WORD = re.compile(r"\s+")
# A sentence ends at . ! ? or … (with any closing quotes or brackets) followed by
# whitespace; the next sentence starts after that whitespace.
_SENTENCE = re.compile(r"(?<=[.!?…])[\"'”’»)\]]*\s+")
# Words after which a full stop does not end a sentence. Lowercase, no dot.
_ABBREVIATIONS = {
    "e.g", "i.e", "cf", "vs", "al", "fig", "figs", "no", "nos", "vol", "pp", "ch", "sec",
    "dr", "mr", "mrs", "ms", "prof", "st", "jr", "sr", "approx", "incl", "resp", "min", "max",
    "např", "tzv", "tj", "tzn", "mj", "př", "str", "obr", "tab", "kap", "odst", "písm",
    "doc", "ing", "mgr", "mudr", "phdr", "judr", "bc", "popř", "cca",
}
_WORD_BEFORE = re.compile(r"(\S+?)[.!?…]+$")


def _paragraph_cuts(text: str, a: int, b: int) -> list[int]:
    return [m.end() for m in _PARAGRAPH.finditer(text, a, b) if m.end() < b]


def _line_cuts(text: str, a: int, b: int) -> list[int]:
    return [m.end() for m in _LINE.finditer(text, a, b) if m.end() < b]


def _word_cuts(text: str, a: int, b: int) -> list[int]:
    return [m.end() for m in _WORD.finditer(text, a, b) if m.end() < b]


def _ends_sentence(text: str, match: re.Match) -> bool:
    """Whether the punctuation before a _SENTENCE match really ends a sentence."""
    following = text[match.end()] if match.end() < len(text) else ""
    if following and (following.islower() or following in ",;:"):
        return False
    # The match starts after the punctuation, before any closing quotes.
    before = _WORD_BEFORE.search(text, max(0, match.start() - 40), match.start())
    if before is None:
        return True
    word = before.group(1).lower().lstrip("(\"'“‘«")
    if word in _ABBREVIATIONS:
        return False
    if len(word) == 1 and word.isalpha():          # an initial: "J. Smith"
        return False
    if word.isdigit() and len(word) <= 2:            # a list number: "1. Introduction"
        return False
    return True


def _sentence_cuts(text: str, a: int, b: int) -> list[int]:
    cuts = {m.end() for m in _SENTENCE.finditer(text, a, b)
            if m.end() < b and _ends_sentence(text, m)}
    # A paragraph end also ends a sentence, as after a heading without a full stop.
    cuts.update(_paragraph_cuts(text, a, b))
    return sorted(cuts)


# Finest last. `recursive` tries sentence ends before line ends: in text from a
# PDF most line ends are only where the line ran out of width.
_LEVELS = {
    "recursive": (_paragraph_cuts, _sentence_cuts, _line_cuts, _word_cuts),
    "sentence": (_sentence_cuts, _word_cuts),
    "paragraph": (_sentence_cuts, _line_cuts, _word_cuts),    # within one paragraph
    "heading": (_paragraph_cuts, _sentence_cuts, _line_cuts, _word_cuts),
    "semantic": (_paragraph_cuts, _sentence_cuts, _line_cuts, _word_cuts),   # within one topic
}


def sentences(text: str) -> list[tuple[int, int]]:
    """[start, end) of each sentence (a paragraph end also ends one)."""
    cuts = _sentence_cuts(text, 0, len(text))
    return list(zip([0, *cuts], [*cuts, len(text)]))


def _split(text: str, a: int, b: int, levels: tuple, size: int) -> list[tuple[int, int]]:
    """Contiguous pieces covering [a, b), none longer than `size`."""
    if b - a <= size:
        return [(a, b)]
    for depth, find in enumerate(levels):
        cuts = find(text, a, b)
        if cuts:
            pieces = []
            for start, end in zip([a, *cuts], [*cuts, b]):
                pieces += _split(text, start, end, levels[depth + 1:], size)
            return pieces
    return [(start, min(start + size, b)) for start in range(a, b, size)]


def _pack(pieces: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """Greedy packing of contiguous pieces, each next chunk going back up to `overlap`."""
    chunks, i, n = [], 0, len(pieces)
    while i < n:
        j = i + 1
        while j < n and pieces[j][1] - pieces[i][0] <= size:
            j += 1
        chunks.append((pieces[i][0], pieces[j - 1][1]))
        if j >= n:
            break
        end = pieces[j - 1][1]
        k = j
        while k - 1 > i and end - pieces[k - 1][0] <= overlap:
            k -= 1
        # The next chunk must have room for at least one new piece.
        while k < j and pieces[j][1] - pieces[k][0] > size:
            k += 1
        i = k
    return chunks


def _fixed(a: int, b: int, size: int, overlap: int) -> list[tuple[int, int]]:
    step = size - overlap
    windows = []
    for start in range(a, b, step):
        windows.append((start, min(start + size, b)))
        if start + size >= b:
            break
    return windows


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _fold_small(spans: list[tuple[int, int]], min_size: int, size: int) -> list[tuple[int, int]]:
    """Merges chunks shorter than `min_size` into the smaller neighbour that has room."""
    spans = list(spans)
    i = 0
    while i < len(spans) and len(spans) > 1:
        start, end = spans[i]
        if end - start >= min_size:
            i += 1
            continue
        before = spans[i - 1] if i > 0 else None
        after = spans[i + 1] if i + 1 < len(spans) else None
        fits_before = before is not None and end - before[0] <= size
        fits_after = after is not None and after[1] - start <= size
        if fits_before and (not fits_after or before[1] - before[0] <= after[1] - after[0]):
            spans[i - 1:i + 1] = [(before[0], max(before[1], end))]
            i -= 1
        elif fits_after:
            spans[i:i + 2] = [(start, max(end, after[1]))]
        elif before is not None:
            # No neighbour has room; a too-small chunk is worse than a slightly big one.
            spans[i - 1:i + 1] = [(before[0], max(before[1], end))]
            i -= 1
        else:
            spans[i:i + 2] = [(start, max(end, after[1]))]
    return spans


# Headings -------------------------------------------------------------------

_MARKDOWN_HEADING = re.compile(r"#{1,6}\s+(.+?)\s*#*")
_NUMBERED = re.compile(r"(?:\d{1,2}(?:\.\d{1,2})*\.?|[IVX]{1,4}\.|[A-Z]\.)\s+\S")
_NOT_A_HEADING_END = ".,;:!?"
_MAX_HEADING_WORDS = 12
_LINES = re.compile(r"[^\n]+")


def headings(text: str) -> list[Heading]:
    """Lines that look like headings.

    Markdown `#` lines always count. Otherwise a line counts when it is short
    for this document, starts with a capital or a section number, has no
    closing punctuation, and stands on its own: the text before it ended a
    sentence or a paragraph, and the next line starts a new one. In text
    extracted from a PDF that catches titles and section heads, and rarely a
    wrapped line, which starts lowercase or follows an unfinished sentence.
    """
    lines = [(m.start(), m.end()) for m in _LINES.finditer(text)]
    lengths = sorted(e - s for s, e in lines if e - s >= 20)
    typical = lengths[len(lengths) // 2] if lengths else 80
    limit = max(30, min(100, typical * 0.75))
    found = []
    for index, (start, end) in enumerate(lines):
        line = text[start:end].strip()
        markdown = _MARKDOWN_HEADING.fullmatch(line)
        if markdown:
            found.append(Heading(start, end, markdown.group(1)))
            continue
        if not 2 <= len(line) <= limit or line[-1] in _NOT_A_HEADING_END:
            continue
        if not (line[0].isupper() or _NUMBERED.match(line)) or len(line.split()) > _MAX_HEADING_WORDS:
            continue
        if index > 0:
            previous_end = lines[index - 1][1]
            gap = text[previous_end:start]
            previous = text[lines[index - 1][0]:previous_end].rstrip()
            if "\n\n" not in gap and previous[-1:] not in ".!?:":
                continue
        if index + 1 < len(lines):
            following = text[lines[index + 1][0]:lines[index + 1][1]].lstrip()
            if following[:1].islower():
                continue
        found.append(Heading(start, end, line))
    return found


def _sections(text: str, found: list[Heading], min_size: int) -> list[tuple[int, int]]:
    """[start, end) of each section: one before the first heading, one per heading.

    A section too short to stand alone (a heading straight before another
    heading) joins the one after it.
    """
    starts = sorted({0, *(h.start for h in found)})
    sections = list(zip(starts, [*starts[1:], len(text)]))
    merged = []
    carry = None
    for start, end in sections:
        if carry is not None:
            start = carry
        if len(text[start:end].strip()) < max(min_size, 1) and end < len(text):
            carry = start
            continue
        carry = None
        merged.append((start, end))
    if carry is not None:
        merged.append((carry, len(text)))
    return merged


# Chunking -------------------------------------------------------------------

def chunk(text: str, params: Params, chars_per_token: float,
          breaks: list[int] | None = None) -> tuple[list[Chunk], list[Heading]]:
    """The chunks of a derived text, in order, and the headings found in it. The
    `semantic` strategy needs `breaks`, the positions where the topic changes."""
    size, overlap, min_size = params.in_chars(chars_per_token)
    found = headings(text)

    if params.strategy == "heading":
        sections = _sections(text, found, min_size)
    elif params.strategy in ("paragraph", "semantic"):
        if params.strategy == "semantic" and breaks is None:
            raise ChunkingError("semantic_needs_breaks")
        cuts = _paragraph_cuts(text, 0, len(text)) if params.strategy == "paragraph" else sorted(
            {b for b in breaks if 0 < b < len(text)})
        starts = [0, *cuts]
        sections = list(zip(starts, [*starts[1:], len(text)]))
    else:
        sections = [(0, len(text))]

    spans: list[tuple[int, int]] = []
    group: list[tuple[int, int]] = []     # chunks folded together only within a group
    for a, b in sections:
        if params.strategy == "fixed":
            cut = _fixed(a, b, size, overlap)
        else:
            cut = _pack(_split(text, a, b, _LEVELS[params.strategy], size), size, overlap)
        trimmed = [span for span in (_trim(text, s, e) for s, e in cut) if span[1] > span[0]]
        if params.strategy == "heading":
            spans += _fold_small(trimmed, min_size, size)
        else:
            group += trimmed
    if params.strategy != "heading":
        # Small paragraphs may join their neighbours; sections never mix.
        spans = _fold_small(group, min_size, size) if params.strategy != "fixed" else group

    heading_starts = [h.start for h in found]
    chunks = []
    for start, end in spans:
        at = bisect_right(heading_starts, start) - 1
        chunks.append(Chunk(start, end, found[at].text if at >= 0 else None))
    return chunks, found


def prefix(title: str | None, heading: str | None, params: Params) -> str:
    """What goes in front of a chunk's text when it is embedded."""
    parts = []
    if params.prepend_title and title:
        parts.append(title)
    if params.prepend_heading and heading and heading != title:
        parts.append(heading)
    return "\n".join(parts) + "\n\n" if parts else ""
