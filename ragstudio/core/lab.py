"""What the Chunking Lab shows for one document and one set of parameters."""

from bisect import bisect_right
from pathlib import Path

from . import chunking, semantic, tokens
from .text import Derived


def chunk_document(repo, document: dict, derived: Derived, params: chunking.Params,
                   embedding_model: str | None = None) -> dict:
    """Chunks with their raw spans, pages and sizes, plus totals.

    Positions are code points of the derived text the client was sent; the
    chunk text itself is not repeated, the client slices it from that text.
    `semantic` finds its cuts with `embedding_model` (raises EmbedError).
    """
    ratio = tokens.ratio(repo, document)
    per_token = ratio["chars_per_token"]
    cuts = (semantic.breaks(repo, embedding_model, derived.text, params.breakpoint)
            if params.strategy == "semantic" else None)
    found_chunks, found_headings = chunking.chunk(derived.text, params, per_token, cuts)

    pages = repo.document_pages(document["id"])
    page_ends = [page["raw_end"] for page in pages]
    title = document["title"] or Path(document["filename"]).stem

    chunks, previous_end = [], None
    overlap_chars = 0
    for number, found in enumerate(found_chunks, 1):
        raw_start, raw_end = derived.to_raw(found.start, found.end)
        page_index = min(bisect_right(page_ends, raw_start), len(pages) - 1)
        head = chunking.prefix(title, found.heading, params)
        chars = len(head) + found.end - found.start
        if previous_end is not None:
            overlap_chars += max(0, previous_end - found.start)
        previous_end = found.end
        chunks.append({
            "n": number, "start": found.start, "end": found.end, "raw_start": raw_start, "raw_end": raw_end,
            "page": pages[page_index]["page_no"], "heading": found.heading, "prefix": head,
            "chars": chars, "tokens": tokens.estimate(chars, per_token),
        })

    size_chars, overlap_limit, min_chars = params.in_chars(per_token)
    token_counts = [c["tokens"] for c in chunks]
    return {
        "chunks": chunks,
        "headings": [{"start": h.start, "end": h.end, "text": h.text} for h in found_headings],
        "ratio": ratio,
        "limits": {"size_chars": size_chars, "overlap_chars": overlap_limit, "min_chars": min_chars},
        "stats": {
            "count": len(chunks),
            "tokens_total": sum(token_counts),
            "tokens_min": min(token_counts, default=0),
            "tokens_max": max(token_counts, default=0),
            "tokens_avg": round(sum(token_counts) / len(chunks)) if chunks else 0,
            "overlap_tokens": tokens.estimate(overlap_chars, per_token),
            "text_tokens": tokens.estimate(len(derived.text), per_token),
        },
    }
