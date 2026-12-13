"""Building what retrieval searches: a chunk set for the library, and its vectors.

Building is per document and idempotent. A document already chunked with the
same parameters and the same chars/token ratio is skipped; its vectors are
already cached. So an interrupted build is resumed by building again.
"""

from bisect import bisect_right
from pathlib import Path

from . import chunking, jobs, library, ollama_api, pipeline, semantic, techniques, tokens
from .embed import EmbedError, cache
from .llm import LlmError


def chunk_set_id(repo, config: dict) -> int:
    hash_, canonical = pipeline.chunk_set_key(config)
    return repo.chunk_set(hash_, canonical)


def find_chunk_set_id(repo, config: dict) -> int | None:
    """The chunk set for a configuration if one was created, else None. Status checks and
    estimates use this, so looking at a configuration never leaves an empty set behind."""
    return repo.find_chunk_set(pipeline.chunk_set_key(config)[0])


def chunk_document(repo, document: dict, config: dict) -> tuple[list[dict], float]:
    """A document's chunks for a configuration, as rows for the chunks table. With contextual
    retrieval, each chunk's prefix also holds what the model wrote about it. Raises EmbedError
    (semantic cuts) and LlmError (contextual)."""
    per_token = tokens.ratio(repo, document)["chars_per_token"]
    params = pipeline.chunk_params(config)
    derived = library.view(repo, document["id"], "clean", config["parsing"])
    cuts = (semantic.breaks(repo, config["embedding"]["model"], derived.text, params.breakpoint)
            if params.strategy == "semantic" else None)
    found, _ = chunking.chunk(derived.text, params, per_token, cuts)
    pages = repo.document_pages(document["id"])
    page_ends = [page["raw_end"] for page in pages]
    title = document["title"] or Path(document["filename"]).stem
    rows = []
    for seq, piece in enumerate(found, 1):
        raw_start, raw_end = derived.to_raw(piece.start, piece.end)
        head = chunking.prefix(title, piece.heading, params)
        body = derived.text[piece.start:piece.end]
        if config["contextual"]["method"] == "llm":
            jobs.check_stop()                        # between notes: those written so far are kept
            jobs.report("situating", done=seq - 1, total=len(found))
            note = techniques.situate(repo, config["contextual"], title, piece.heading, derived.text,
                                      piece.start, piece.end)
            head = f"{head}{note}\n\n" if note else head
        rows.append({
            "seq": seq, "start": piece.start, "end": piece.end, "raw_start": raw_start, "raw_end": raw_end,
            "page": pages[min(bisect_right(page_ends, raw_start), len(pages) - 1)]["page_no"],
            "heading": piece.heading, "body": body, "prefix": head,
            "tokens": tokens.estimate(len(head) + len(body), per_token),
        })
    return rows, per_token


def embedded_text(chunk: dict) -> str:
    """What is embedded (and what BM25 reads) for a chunk: its prefix (title, heading,
    contextual note) and its text. Sources show the text only."""
    return chunk["prefix"] + chunk["body"]


def cut_digest(config: dict) -> str | None:
    """The digest of the embedding model that finds semantic cuts; None when the strategy is
    not semantic or the model cannot be asked (Ollama off: nothing can be rebuilt then anyway)."""
    if config["chunking"]["strategy"] != "semantic":
        return None
    try:
        installed = ollama_api.model(config["embedding"]["model"])
    except ollama_api.OllamaUnavailable:
        return None
    return installed["digest"] if installed else None


def _is_stale(row: dict | None, config: dict, ratio: float, digest: str | None) -> bool:
    if row is None:
        return True
    if config["chunking"]["unit"] == "tokens" and abs(row["chars_per_token"] - ratio) > 1e-9:
        return True
    # Cut by another build of the model. Rows cut before digests were recorded are kept.
    return digest is not None and row["cut_digest"] is not None and row["cut_digest"] != digest


def stale_documents(repo, config: dict, set_id: int | None) -> list[dict]:
    """Documents not chunked for this set yet, or chunked with a ratio (or, for semantic cuts,
    an embedding model build) that has changed since. With no set (None), every document."""
    built = repo.chunk_set_documents(set_id) if set_id is not None else {}
    digest = cut_digest(config) if built else None
    return [document for document in repo.documents()
            if _is_stale(built.get(document["id"]), config, tokens.ratio(repo, document)["chars_per_token"], digest)]


def status(repo, config: dict) -> dict:
    """How far the index for a configuration is: chunked documents, chunks, vectors missing."""
    set_id = find_chunk_set_id(repo, config)
    documents = repo.documents()
    stale = stale_documents(repo, config, set_id)
    chunks = repo.chunks(set_id) if set_id is not None else []
    result = {"set_id": set_id, "documents": len(documents), "stale": len(stale), "chunks": len(chunks),
              "tokens": sum(c["tokens"] for c in chunks), "to_embed": None, "embedding_error": None}
    try:
        result["to_embed"] = cache.missing_count(repo, config["embedding"]["model"], [embedded_text(c) for c in chunks])
    except Exception as error:   # EmbedError: Ollama down or the model not installed
        result["embedding_error"] = getattr(error, "code", "unexpected")
    return result


def build_document(repo, config: dict, set_id: int, document: dict) -> dict:
    """Chunks one document (if stale) and embeds its chunks (those not cached). One job item.

    BM25 alone needs no vectors, so with that method the build only chunks and works with Ollama off.
    """
    built = repo.chunk_set_documents(set_id).get(document["id"])
    ratio = tokens.ratio(repo, document)["chars_per_token"]
    digest = cut_digest(config)
    if _is_stale(built, config, ratio, digest):
        try:
            rows, ratio = chunk_document(repo, document, config)
        except EmbedError as error:
            return {"item": document["filename"], "status": "failed", "code": f"embed.{error.code}"}
        except chunking.ChunkingError as error:
            return {"item": document["filename"], "status": "failed", "code": error.code}
        except LlmError as error:
            return {"item": document["filename"], "status": "failed", "code": f"llm.{error.code}"}
        repo.store_chunks(set_id, document["id"], rows, ratio, digest)
    chunks = repo.chunks(set_id, [document["id"]])
    if config["retrieval"]["method"] == "bm25":
        return {"item": document["filename"], "status": "done", "chunks": len(chunks), "embedded": 0}
    try:
        _, embedded = cache.embed(repo, config["embedding"]["model"], [embedded_text(c) for c in chunks], "document")
    except EmbedError as error:
        return {"item": document["filename"], "status": "failed", "code": f"embed.{error.code}"}
    return {"item": document["filename"], "status": "done", "chunks": len(chunks), "embedded": embedded}
