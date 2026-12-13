import struct
import threading

import numpy as np
import pytest

from ragstudio.core import pdf, png, text
from tests.pdfs import FONT_SIZE, PAGE_SIZE, handbook, line_y, make_pdf


@pytest.fixture
def book(tmp_path):
    return handbook(tmp_path / "book.pdf")


class TestExtract:
    def test_pages_text_size_and_title(self, book):
        extracted = pdf.extract(book)
        assert len(extracted.pages) == 4
        assert extracted.title == "ACME Handbook"
        page = extracted.pages[1]
        assert (page.width, page.height) == PAGE_SIZE
        assert page.text.startswith("ACME Clinical Handbook\r\nNeutrophils dominate")
        assert "inter￾national" in page.text            # pdfium's own de-hyphenation

    def test_unreadable_file(self, tmp_path):
        bad = tmp_path / "bad.pdf"
        bad.write_bytes(b"not a pdf at all")
        with pytest.raises(pdf.PdfError) as error:
            pdf.extract(bad)
        assert error.value.code == "unreadable"

    def test_threads_are_serialised(self, book):
        results, errors = [], []

        def work():
            try:
                results.append(len(pdf.extract(book).pages))
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=work) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == [] and results == [4] * 8


class TestHighlight:
    def test_boxes_sit_on_the_right_line(self, book):
        page_text = pdf.extract(book).pages[1].text
        start = page_text.index("followed")
        rects = pdf.highlight(book, 1, start, start + len("followed"))
        assert len(rects) == 1
        rect = rects[0]
        # Line 2 of page 2 (0: header, 1: "Neutrophils...", 2: "...followed by an inter-").
        baseline_from_top = PAGE_SIZE[1] - line_y(2)
        assert rect.y0 < baseline_from_top <= rect.y1 + 3
        assert rect.y1 - rect.y0 <= FONT_SIZE * 1.5
        assert 72 < rect.x0 < rect.x1 < PAGE_SIZE[0]

    def test_a_span_over_two_lines_gives_two_boxes(self, book):
        page_text = pdf.extract(book).pages[1].text
        start = page_text.index("inter")
        end = page_text.index("consensus")
        rects = pdf.highlight(book, 1, start, end)
        assert len(rects) == 2
        assert rects[0].y1 <= rects[1].y0 + 1        # second line below the first

    def test_empty_span_has_no_boxes(self, book):
        assert pdf.highlight(book, 0, 5, 5) == []


class TestRender:
    def test_png_with_the_expected_size(self, book):
        image = pdf.render(book, 0, 1.5)
        assert image.startswith(b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", image[16:24])
        assert abs(width - PAGE_SIZE[0] * 1.5) <= 1 and abs(height - PAGE_SIZE[1] * 1.5) <= 1


class TestPng:
    def test_encodes_rgb_and_grey(self):
        for pixels in (np.zeros((3, 4, 3), np.uint8), np.full((2, 5), 255, np.uint8)):
            data = png.encode(pixels)
            assert data[12:16] == b"IHDR"
            assert struct.unpack(">II", data[16:24]) == (pixels.shape[1], pixels.shape[0])

    def test_refuses_other_dtypes(self):
        with pytest.raises(ValueError):
            png.encode(np.zeros((2, 2, 3), np.float32))


class TestEndToEndSpan:
    """The point of the offset map: a span picked in cleaned text lands on the right page and line."""

    def test_cleaned_span_to_page_and_boxes(self, tmp_path):
        book = handbook(tmp_path / "book.pdf", pages=4)
        extracted = pdf.extract(book)
        raw, spans = text.join_pages([page.text for page in extracted.pages])
        derived = text.clean(raw, spans)
        start = derived.text.index("international consensus")
        raw_start, raw_end = derived.to_raw(start, start + len("international consensus"))
        page_index = next(i for i, (s, e) in enumerate(spans) if s <= raw_start < e)
        assert page_index == 1
        local = raw_start - spans[page_index][0], raw_end - spans[page_index][0]
        rects = pdf.highlight(book, page_index, *local)
        assert len(rects) == 2                     # "inter-" on one line, "national consensus" on the next


def test_single_page_pdf(tmp_path):
    path = make_pdf(tmp_path / "one.pdf", [["Hello world"]])
    assert pdf.extract(path).pages[0].text == "Hello world"
