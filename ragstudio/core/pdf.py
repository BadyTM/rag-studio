"""Everything the app does with pdfium, and the only module that imports it.

Two rules hold here:

- pdfium is not thread-safe, so every call holds ENGINE. Without it two threads
  inside the library take the whole process down with no Python traceback.
- The text of a page is pdfium's own `get_text_range`, unchanged, line breaks
  (`\\r\\n`) included. That is what makes a position in the stored raw text a
  position pdfium understands, which is how a span turns into highlight boxes.
  pdfium counts in UTF-16 units and Python in code points; the two differ only
  for characters outside the BMP, and `_utf16_positions` converts.
"""

import threading
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

from . import png

ENGINE = threading.Lock()


class PdfError(Exception):
    """A PDF that cannot be opened. `code` is shown to the user via i18n."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Page:
    text: str
    width: float      # PDF points
    height: float


@dataclass(frozen=True)
class Extracted:
    pages: list[Page]
    title: str | None


@dataclass(frozen=True)
class Rect:
    """A highlight box in PDF points, origin at the top-left of the page."""
    x0: float
    y0: float
    x1: float
    y1: float


def _open(path: Path) -> pdfium.PdfDocument:
    try:
        return pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as error:
        raise PdfError("encrypted" if "password" in str(error).lower() else "unreadable") from error


def extract(path: str | Path) -> Extracted:
    """The text and size of every page, plus the title from the metadata."""
    with ENGINE:
        document = _open(Path(path))
        try:
            pages = []
            for index in range(len(document)):
                page = document[index]
                textpage = page.get_textpage()
                try:
                    width, height = page.get_size()
                    pages.append(Page(textpage.get_text_range(), width, height))
                finally:
                    textpage.close()
                    page.close()
            title = (document.get_metadata_dict().get("Title") or "").strip() or None
        finally:
            document.close()
    return Extracted(pages, title)


def _utf16_positions(text: str) -> list[int]:
    """pdfium's character index for every Python index in `text`."""
    positions, unit = [], 0
    for char in text:
        positions.append(unit)
        unit += 2 if ord(char) > 0xFFFF else 1
    return positions


def highlight(path: str | Path, page_index: int, start: int, end: int) -> list[Rect]:
    """Boxes covering characters [start, end) of a page's text, one per line run.

    `start`/`end` are indices into that page's text as returned by `extract`.
    Line breaks and characters without a box are skipped; neighbours on the
    same line are merged, so a highlighted sentence is a few rectangles rather
    than one per glyph.
    """
    with ENGINE:
        document = _open(Path(path))
        try:
            page = document[page_index]
            textpage = page.get_textpage()
            try:
                height = page.get_size()[1]
                text = textpage.get_text_range()
                positions = _utf16_positions(text)
                boxes = []
                for index in range(max(start, 0), min(end, len(text))):
                    if text[index] in "\r\n":
                        continue
                    left, bottom, right, top = textpage.get_charbox(positions[index])
                    if right > left and top > bottom:
                        boxes.append((left, bottom, right, top))
            finally:
                textpage.close()
                page.close()
        finally:
            document.close()

    rects: list[list[float]] = []
    for left, bottom, right, top in boxes:
        if rects:
            last = rects[-1]
            line_height = last[3] - last[1]
            same_line = abs(bottom - last[1]) < line_height * 0.6 and left >= last[0] - 1
            if same_line and left <= last[2] + line_height:
                last[1], last[2], last[3] = min(last[1], bottom), max(last[2], right), max(last[3], top)
                continue
        rects.append([left, bottom, right, top])
    return [Rect(left, height - top, right, height - bottom) for left, bottom, right, top in rects]


def render(path: str | Path, page_index: int, scale: float) -> bytes:
    """One page as a PNG, `scale` pixels per PDF point."""
    with ENGINE:
        document = _open(Path(path))
        try:
            page = document[page_index]
            try:
                bitmap = page.render(scale=scale, rev_byteorder=True)
                pixels = bitmap.to_numpy().copy()
                bitmap.close()
            finally:
                page.close()
        finally:
            document.close()
    return png.encode(pixels)
