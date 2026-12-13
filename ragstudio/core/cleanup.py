"""Clean cache: removing vectors nothing can ask for again.

Vectors are cached by the sha256 of the exact text embedded, so
what a vector belongs to is only known by hashing every text that may still be
embedded and keeping those. Everything else is an orphan: chunks of deleted
documents, summaries replaced, sentences of a document no longer cut semantically.

Kept, under every cached model's prefixes:
- documents: every stored chunk (prefix + text), the current summaries, and the
  sentences semantic chunk sets cut their documents at;
- queries: every eval question, every question asked in Ask mode and its rewrite,
  and every stored model reply searched with (HyDE passages, multi-query wordings).

A model Ollama now has under another digest (re-pulled with new weights) or with
other prefixes is dropped whole: its vectors can never be looked up again. With
Ollama off that cannot be told, so no model is dropped.

Runs as a job: the job queue runs one job at a time, so no index build stores
vectors while their chunks are being judged orphans.
"""

import logging
import sqlite3
from contextlib import nullcontext

from . import library, ollama_api, semantic, techniques
from .embed import cache, prefixes

log = logging.getLogger(__name__)


def _query_texts(repo) -> set[str]:
    texts = set()
    for text in repo.asked_texts():
        texts.add(text)
        texts.add(" ".join(text.split()))                  # a HyDE passage, as searched
        texts.update(techniques.variants(text))           # multi-query wordings, as searched
    return texts


def _document_texts(repo) -> set[str]:
    texts = set(repo.chunk_texts()) | set(repo.document_summaries().values())
    for chunk_set in repo.chunk_sets():
        params = chunk_set["params"]
        if params["chunking"]["strategy"] != "semantic":
            continue
        for doc_id in repo.chunk_set_documents(chunk_set["id"]):
            derived = library.view(repo, doc_id, "clean", params["parsing"])
            texts.update(semantic.embedded_sentences(derived.text))
    return texts


def superseded_models(repo) -> list[int] | None:
    """Ids of cached models Ollama has under another digest or other prefixes; None with Ollama off."""
    try:
        installed = {m["name"]: m["digest"] for m in ollama_api.models()}
    except ollama_api.OllamaUnavailable:
        return None
    return [m["id"] for m in repo.embedding_models() if m["name"] in installed
            and (installed[m["name"]] != m["digest"] or prefixes(m["name"]) != (m["query_prefix"], m["doc_prefix"]))]


def clean(repo, quiet=lambda: nullcontext(True)) -> dict:
    """Removes orphaned vectors (and superseded models), then compacts the database. A job item.

    VACUUM holds up the writer thread for as long as it takes, so it runs inside `quiet()`
    (Jobs.quiet): only when no question is being answered, and no new one starts meanwhile.
    Otherwise it is left for the next clean; the vectors are gone either way."""
    dropped = superseded_models(repo)
    models = [m for m in repo.embedding_models() if m["id"] not in (dropped or [])]
    queries, documents = _query_texts(repo), _document_texts(repo)
    keep = set()
    for query_prefix, doc_prefix in {(m["query_prefix"], m["doc_prefix"]) for m in models}:
        keep.update(cache.sha(query_prefix + text) for text in queries)
        keep.update(cache.sha(doc_prefix + text) for text in documents)
    removed = repo.clean_vectors(keep, dropped or [])
    vacuumed = False
    with quiet() as idle:
        if idle:
            try:
                repo.vacuum()
                vacuumed = True
            except sqlite3.Error:
                log.warning("VACUUM after cleaning the embedding cache failed", exc_info=True)
    return {"item": "cache", "status": "done", **removed, "models": len(dropped or []),
            "models_checked": dropped is not None, "vacuumed": vacuumed}
