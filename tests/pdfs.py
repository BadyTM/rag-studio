"""Writes small, real PDFs for tests, by hand.

A PDF with Helvetica text needs nothing but a few objects and a cross-reference
table, so the tests need no PDF library -- and pypdfium2 stays confined to
core/pdf.py. Text is ASCII: the standard fonts have no
glyphs for Czech, which the text-file tests cover instead.
"""

from pathlib import Path

PAGE_SIZE = (595, 842)        # A4 in points
TOP, LINE, FONT_SIZE = 790, 16, 11


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def line_y(index: int) -> int:
    """Baseline of the index-th line on a page, in PDF coordinates (origin bottom-left)."""
    return TOP - index * LINE


def make_pdf(path: Path, pages: list[list[str]], title: str | None = None) -> Path:
    """One page per list of lines, top to bottom."""
    width, height = PAGE_SIZE
    page_count = len(pages)
    # Objects: 1 catalog, 2 page tree, 3 font, 4 info, then a page and its content per page.
    first_page = 5
    bodies: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        ("<< /Type /Pages /Count %d /Kids [%s] >>" % (
            page_count, " ".join(f"{first_page + 2 * i} 0 R" for i in range(page_count)))).encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        f"<< /Title ({_escape(title or '')}) >>".encode(),
    ]
    for index, lines in enumerate(pages):
        content = "".join(f"BT /F1 {FONT_SIZE} Tf 72 {line_y(n)} Td ({_escape(line)}) Tj ET\n"
                          for n, line in enumerate(lines)).encode("cp1252")
        bodies.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {first_page + 2 * index + 1} 0 R >>").encode())
        bodies.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(bodies, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(bodies) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(bodies) + 1} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path


BODY = [
    ["Haemostasis begins within seconds of injury.", "Platelets adhere to exposed collagen.",
     "A fibrin clot closes the wound."],
    ["Neutrophils dominate the first two days.", "The inflammatory phase is followed by an inter-",
     "national consensus on proliferation."],
    ["Fibroblasts lay down new collagen.", "Granulation tissue fills the defect.",
     "Epithelial cells migrate across the surface."],
    ["Remodelling may continue for a year.", "The scar regains most of its strength.",
     "Smoking and diabetes delay healing."],
]


def handbook(path: Path, pages: int = 4) -> Path:
    """A document with a running header, page-number footers and a hyphenated word.

    pdfium returns the hyphenated "inter-" / "national" on page 2 as
    "inter\\ufffenational": it joins such words itself.
    """
    content = [["ACME Clinical Handbook", *BODY[(number - 1) % len(BODY)], f"Page {number} of {pages}"]
               for number in range(1, pages + 1)]
    return make_pdf(path, content, title="ACME Handbook")
