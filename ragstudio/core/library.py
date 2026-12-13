"""Importing files into the library, and reading them back as text and pages.

An imported file is copied into the data folder under its sha256, so the
library keeps working when the original is moved or deleted, and importing the
same file twice is noticed for free.
"""

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from .. import config
from . import pdf, text

KINDS = {".pdf": "pdf", ".txt": "txt", ".md": "md"}


class LibraryError(Exception):
    """A file that cannot be imported. `code` is translated by the frontend."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class PageSpan:
    start: int
    end: int
    width: float | None = None
    height: float | None = None


@dataclass(frozen=True)
class Parsed:
    sha256: str
    kind: str
    title: str | None
    raw_text: str
    pages: list[PageSpan]
    language: str | None


def kind_of(filename: str) -> str:
    kind = KINDS.get(Path(filename).suffix.lower())
    if kind is None:
        raise LibraryError("unsupported_type")
    return kind


def parse(path: Path, filename: str) -> Parsed:
    """Reads a file into raw text and page spans. Raises LibraryError."""
    kind = kind_of(filename)
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if kind == "pdf":
        try:
            extracted = pdf.extract(path)
        except pdf.PdfError as error:
            raise LibraryError(error.code) from error
        raw, spans = text.join_pages([page.text for page in extracted.pages])
        pages = [PageSpan(start, end, page.width, page.height)
                 for (start, end), page in zip(spans, extracted.pages)]
        title = extracted.title
    else:
        raw = text.decode(data)
        pages, title = [PageSpan(0, len(raw))], None
    if not raw.strip():
        # A scanned PDF has pages but no text layer, and there is no OCR yet.
        raise LibraryError("no_text")
    return Parsed(sha, kind, title, raw, pages, text.detect_language(raw))


def import_file(path: Path, filename: str, repo) -> dict:
    """Imports one uploaded file and removes it from `incoming`. Never raises.

    Returns {"item", "status": "imported" | "duplicate" | "failed", "id"? , "code"?}.
    """
    name = Path(filename).name
    try:
        parsed = parse(path, name)
        existing = repo.document_id_by_sha(parsed.sha256)
        if existing is not None:
            return {"item": name, "status": "duplicate", "id": existing}
        stored_name = parsed.sha256 + Path(name).suffix.lower()
        destination = config.files_dir() / stored_name
        if not destination.exists():
            shutil.copyfile(path, destination)
        doc_id = repo.add_document(parsed, name, stored_name)
        return {"item": name, "status": "imported", "id": doc_id}
    except LibraryError as error:
        return {"item": name, "status": "failed", "code": error.code}
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def stored_path(document: dict) -> Path:
    return config.files_dir() / document["stored_name"]


def view(repo, doc_id: int, mode: str, options: dict) -> text.Derived:
    """The text shown for a document: raw, or cleaned with the given options."""
    raw = repo.document_text(doc_id)
    if mode == "raw":
        return text.raw_view(raw)
    pages = [(page["raw_start"], page["raw_end"]) for page in repo.document_pages(doc_id)]
    return text.clean(raw, pages, **options)


def page_of(pages: list[dict], raw_position: int) -> dict:
    """The page containing a raw position (or the next one, for a page break)."""
    for page in pages:
        if raw_position < page["raw_end"] or page is pages[-1]:
            return page
    raise ValueError("document has no pages")


MAX_HIGHLIGHT_PAGES = 20


def page_range(pages: list[dict], raw_start: int, raw_end: int) -> tuple[int, int]:
    """First and last page a raw span [raw_start, raw_end) touches."""
    first = page_of(pages, raw_start)["page_no"]
    return first, max(first, page_of(pages, max(raw_start, raw_end - 1))["page_no"])


def locate(repo, document: dict, raw_start: int, raw_end: int) -> dict:
    """Pages and highlight boxes for a raw span: `rects` on the first page, `boxes` per page
    for every page the span covers (the first MAX_HIGHLIGHT_PAGES of them)."""
    pages = repo.document_pages(document["id"])
    first, last = page_range(pages, raw_start, raw_end)
    result = {"page": first, "page_end": last, "raw_start": raw_start, "raw_end": raw_end, "rects": [], "boxes": {}}
    if document["kind"] == "pdf":
        for page in pages[first - 1:min(last, first + MAX_HIGHLIGHT_PAGES - 1)]:
            local_start = max(raw_start, page["raw_start"]) - page["raw_start"]
            local_end = min(raw_end, page["raw_end"]) - page["raw_start"]
            if local_end <= local_start:
                continue
            rects = pdf.highlight(stored_path(document), page["page_no"] - 1, local_start, local_end)
            result["boxes"][page["page_no"]] = [[r.x0, r.y0, r.x1, r.y1] for r in rects]
        result["rects"] = result["boxes"].get(first, [])
    return result


def page_image(document: dict, page_no: int, scale: float) -> bytes:
    """A rendered page, cached on disk by file hash, page and scale."""
    cache = config.page_cache_dir() / document["sha256"]
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{page_no}@{scale:g}.png"
    if target.exists():
        return target.read_bytes()
    image = pdf.render(stored_path(document), page_no - 1, scale)
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(image)
    os.replace(temporary, target)
    return image


def forget_files(document: dict) -> None:
    """Deletes the stored copy and the cached pages of a removed document."""
    try:
        os.remove(stored_path(document))
    except OSError:
        pass
    shutil.rmtree(config.page_cache_dir() / document["sha256"], ignore_errors=True)
