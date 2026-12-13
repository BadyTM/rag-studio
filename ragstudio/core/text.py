"""Raw text, cleaned text, and the map between them.

The raw text of a document is never changed. Cleanup produces a *derived* text
together with a map telling, for every derived character, which raw span it
came from (see `Derived`). Any
span someone picks in the cleaned text therefore has an exact raw span, and
from there a page and highlight boxes.

Every cleanup step goes through `_sub` or `_delete`, which rewrite text and
map together, so no step can forget to keep them in line.
"""

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

PAGE_BREAK = "\f"

CLEANUP_DEFAULTS = {"headers": True, "dehyphenate": True, "whitespace": True}


@dataclass(frozen=True)
class Derived:
    """A derived text and, per character, the raw span it came from.

    `starts[i]`/`ends[i]` delimit the raw text behind derived character i: for
    an untouched character that is just its own position, for a replacement
    ("\r\n" -> "\n", a page break -> "\n\n") the whole replaced stretch.
    `starts` has one extra entry, the raw position just past the end.
    """
    text: str
    starts: list[int] = field(repr=False)
    ends: list[int] = field(repr=False)

    def to_raw(self, start: int, end: int) -> tuple[int, int]:
        """The raw span behind derived characters [start, end)."""
        start = min(max(start, 0), len(self.text))
        end = min(max(end, start), len(self.text))
        if start == end:
            return self.starts[start], self.starts[start]
        return self.starts[start], self.ends[end - 1]


def join_pages(page_texts: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """The raw text of a document and each page's [start, end) in it."""
    spans, position = [], 0
    for text in page_texts:
        spans.append((position, position + len(text)))
        position += len(text) + len(PAGE_BREAK)
    return PAGE_BREAK.join(page_texts), spans


Replacement = str | Callable[[re.Match], str | None]


def _sub(derived: Derived, pattern: str | re.Pattern, replacement: Replacement) -> Derived:
    """re.sub that also rewrites the map to raw.

    Every replacement character maps to the whole raw stretch its match came
    from. A callable replacement may return None to leave that match as it is.
    """
    text, starts, ends = derived.text, derived.starts, derived.ends
    parts, new_starts, new_ends, position = [], [], [], 0
    for match in re.finditer(pattern, text):
        if match.end() == match.start():
            continue
        new = replacement if isinstance(replacement, str) else replacement(match)
        if new is None:
            continue
        parts.append(text[position:match.start()])
        new_starts.extend(starts[position:match.start()])
        new_ends.extend(ends[position:match.start()])
        parts.append(new)
        new_starts.extend([starts[match.start()]] * len(new))
        new_ends.extend([ends[match.end() - 1]] * len(new))
        position = match.end()
    parts.append(text[position:])
    new_starts.extend(starts[position:])
    new_ends.extend(ends[position:])
    return Derived("".join(parts), new_starts, new_ends)


def _delete(derived: Derived, spans: list[tuple[int, int]]) -> Derived:
    """Removes [start, end) spans, given in positions of the derived text."""
    text, starts, ends = derived.text, derived.starts, derived.ends
    parts, new_starts, new_ends, position = [], [], [], 0
    for start, end in sorted(spans):
        start = max(start, position)
        parts.append(text[position:start])
        new_starts.extend(starts[position:start])
        new_ends.extend(ends[position:start])
        position = max(position, end)
    parts.append(text[position:])
    new_starts.extend(starts[position:])
    new_ends.extend(ends[position:])
    return Derived("".join(parts), new_starts, new_ends)


# Headers and footers --------------------------------------------------------

_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n|$)")
_EDGE_LINES = 2           # how many lines at the top and the bottom of a page are candidates
_MAX_HEADER_CHARS = 80    # running heads and footers are short; body sentences usually are not


def _line_key(line: str) -> str:
    """What makes two header lines "the same": case, spacing and numbers ignored."""
    return re.sub(r"\d+", "#", " ".join(line.lower().split()))


def repeated_edge_lines(raw: str, page_spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Raw spans of lines repeated at the top or bottom of most pages.

    A running head, a footer or a page number ("Page 12 of 116" becomes
    "page # of #") shows up on at least half of the pages in the same spot.
    Documents of fewer than three pages are left alone: two pages cannot tell
    a header from a coincidence.
    """
    if len(page_spans) < 3:
        return []
    candidates = []                     # (key, span) per edge line per page
    for start, end in page_spans:
        lines = [(m.start() + start, m.end() + start) for m in _LINE.finditer(raw[start:end]) if m.end() > m.start()]
        lines = [(s, e) for s, e in lines if 0 < len(raw[s:e].strip()) <= _MAX_HEADER_CHARS]
        edge = lines[:_EDGE_LINES] + lines[-_EDGE_LINES:]
        seen = set()
        for span in edge:
            if span not in seen:
                seen.add(span)
                candidates.append((_line_key(raw[span[0]:span[1]]), span))
    counts = Counter(key for key, _ in candidates)
    threshold = max(3, len(page_spans) // 2)
    return [span for key, span in candidates if key and counts[key] >= threshold]


# Cleanup --------------------------------------------------------------------

_HYPHEN_BREAK = re.compile(r"(?<=[^\W\d_])[-­‐]\n(?=[^\W\d_])")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f­￾￿]")

# pdfium joins a word hyphenated at the end of a line by itself: "inter-" + line
# break + "national" comes back as "inter￾national", the marker standing for
# the hyphen and the break it removed.
PDFIUM_HYPHEN = "￾"


# Text set in the old Symbol font comes out of pdfium as private-use characters
# U+F020-U+F0FE, the font's own byte plus 0xF000: "δ" is U+F064, "→" U+F0AE.
# Each maps to one character, so positions stay where they were. The table is
# Adobe's Symbol encoding; Wingdings uses the same range for other glyphs, but
# a wrong bullet reads better than a box.
SYMBOL_FONT = {0xF000 + code: char for code, char in zip(range(0x20, 0x7F), (
    " !∀#∃%&∋()∗+,−./0123456789:;<=>?"
    "≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_"
    "‾αβχδεφγηιϕκλμνοπθρστυϖωξψζ{|}∼"))}
SYMBOL_FONT.update({0xF000 + code: char for code, char in zip(range(0xA0, 0xFF), (
    "€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…⏐⎯↵"
    "ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓"
    "◊⟨®©™∑⎛⎜⎝⎡⎢⎣⎧⎨⎩⎪⟩∫⌠⎮⌡⎞⎟⎠⎤⎥⎦⎫⎬⎭")) if char != ""})
_SYMBOL_CHAR = re.compile("[" + "".join(map(chr, SYMBOL_FONT)) + "]")


def symbols(text: str) -> str:
    """`text` with Symbol-font characters as the Unicode characters they show."""
    return text.translate(SYMBOL_FONT)


def _join_if_lowercase(match: re.Match) -> str | None:
    """'inter-\\nnational' -> 'international'; 'Smith-\\nJones' is left alone."""
    following = match.string[match.end()] if match.end() < len(match.string) else ""
    return "" if following.islower() else None


def clean(raw: str, page_spans: list[tuple[int, int]], headers: bool = True,
          dehyphenate: bool = True, whitespace: bool = True) -> Derived:
    """The cleaned text of a document, with its map back to raw.

    Symbol-font characters are always decoded: a box is never what the page shows.
    """
    derived = raw_view(raw)
    if headers:
        derived = _delete(derived, repeated_edge_lines(raw, page_spans))
    derived = _sub(derived, _SYMBOL_CHAR, lambda match: SYMBOL_FONT[ord(match.group())])
    derived = _sub(derived, r"\r\n|\r", "\n")
    derived = _sub(derived, PAGE_BREAK, "\n\n")
    if dehyphenate:
        derived = _sub(derived, PDFIUM_HYPHEN, "")
        derived = _sub(derived, _HYPHEN_BREAK, _join_if_lowercase)
    else:
        derived = _sub(derived, PDFIUM_HYPHEN, "-\n")
    if whitespace:
        derived = _sub(derived, _CONTROL, "")
        derived = _sub(derived, r"[ \t ]+", " ")
        derived = _sub(derived, r" ?\n ?", "\n")
        derived = _sub(derived, r"\n{3,}", "\n\n")
        derived = _sub(derived, r"^\s+|\s+$", "")
    return derived


def raw_view(raw: str) -> Derived:
    """The raw text itself, mapped onto itself."""
    return Derived(raw, list(range(len(raw) + 1)), list(range(1, len(raw) + 1)))


# Language and size ----------------------------------------------------------

# Czech "a" (and) is left out: English "a" would count as Czech.
_STOPWORDS = {
    "cs": {"je", "se", "na", "v", "ve", "že", "to", "pro", "jako", "nebo", "jsou", "který", "která",
           "které", "s", "z", "do", "při", "také", "není", "jeho", "tak", "po", "od", "i", "ale", "aby",
           "když", "však", "už", "jen", "by", "byl", "být", "podle", "mezi"},
    "en": {"the", "and", "of", "to", "is", "in", "that", "for", "are", "with", "as", "on", "by", "this",
           "it", "be", "from", "or", "an", "which"},
}


def detect_language(text: str, sample: int = 20000) -> str | None:
    """'cs', 'en', or None when the text is too short or is neither.

    Counting common function words is crude, but these are the only two
    languages the app needs to tell apart, and it costs no dependency.
    """
    # An apostrophe keeps a word whole, so "it's" does not leave a Czech "s".
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text[:sample].lower())
    if len(words) < 30:
        return None
    scores = {code: sum(word in stop for word in words) for code, stop in _STOPWORDS.items()}
    best = max(scores, key=scores.get)
    # Real Czech or English prose is a fifth to a third function words; a
    # stray "in" or "a" in German or Slovak stays well under the bar.
    return best if scores[best] >= len(words) * 0.12 else None


def decode(data: bytes) -> str:
    """A text file's content: UTF-8 if it is, else Windows-1250 (Czech), else Latin-1."""
    for encoding in ("utf-8-sig", "cp1250"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")
