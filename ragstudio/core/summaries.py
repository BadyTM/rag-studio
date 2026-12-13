"""Document summaries for routing.

A model writes a few sentences per document saying what it is about, once. Routing
embeds those summaries (cached like any text) and searches only
the documents whose summary is nearest the question, so a big library is not
searched chunk by chunk for a question that belongs to one PDF.

The model reads a digest, not the whole document: its start and evenly spaced
samples of the rest, about 4,000 tokens, which fits a local model's context.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import library, pipeline
from .embed import cache
from .llm import HELPER_EFFORT, Generation, LlmError, complete, output_room  # noqa: F401 (LlmError: what callers catch)
from . import pricing
from .llm import claude_api
from .llm import ollama as ollama_llm

HEAD_CHARS = 7000
SAMPLES = 4
SAMPLE_CHARS = 1500
MAX_TOKENS = 400
NUM_CTX = 8192

SYSTEM = """You write summaries of documents for a search index.

In 3 to 5 sentences of plain text, say what the document is and which topics it covers,
naming its key terms, so that someone searching for one of those topics would find it.
Write in the language of the document. No lists, no headings, no preamble."""

USER = "Document: {title}\n\n{digest}"


def digest(repo, document: dict) -> str:
    """The start of the cleaned text and evenly spaced samples of the rest."""
    text = library.view(repo, document["id"], "clean", pipeline.defaults()["parsing"]).text
    if len(text) <= HEAD_CHARS + SAMPLES * SAMPLE_CHARS:
        return text
    parts = [text[:HEAD_CHARS]]
    rest = len(text) - HEAD_CHARS - SAMPLE_CHARS
    for n in range(1, SAMPLES + 1):
        start = HEAD_CHARS + rest * n // (SAMPLES + 1)
        parts.append(text[start:start + SAMPLE_CHARS])
    return "\n\n[…]\n\n".join(parts)


def prompt(repo, document: dict) -> tuple[str, list[dict]]:
    title = document["title"] or Path(document["filename"]).stem
    return SYSTEM, [{"role": "user", "content": USER.format(title=title, digest=digest(repo, document))}]


def generation(model: dict) -> Generation:
    return Generation(backend=model["backend"], model=model["model"], max_tokens=output_room(model["backend"], MAX_TOKENS),
                      effort=HELPER_EFFORT, num_ctx=NUM_CTX, temperature=0.2 if model["backend"] == "ollama" else None)


def estimate(repo, documents: list[dict], model: dict) -> dict:
    """Calls, tokens and cost of summarising `documents` (counted by the API for Claude, estimated otherwise)."""
    paid = model["backend"] == "api"
    input_tokens = 0
    for document in documents:
        system, messages = prompt(repo, document)
        input_tokens += (claude_api.count_prompt(repo, model["model"], system, messages) if paid
                         else ollama_llm.estimate_prompt_tokens(system, messages))
    output = MAX_TOKENS * len(documents)                  # the summaries themselves
    max_output = generation(model).max_tokens * len(documents)   # and on the API, room to think first
    priced = model["backend"] in ("api", "cli")
    return {"calls": len(documents), "input_tokens": input_tokens, "output_tokens": output,
            "backend": model["backend"], "model": model["model"], "paid": paid,
            "priced": pricing.known(model["model"]),
            "cost_usd": pricing.cost(model["model"], input_tokens, round(output * 0.4)) if priced else 0.0,
            "cost_max_usd": pricing.cost(model["model"], input_tokens, max_output) if priced else 0.0}


def summarize(repo, document: dict, model: dict) -> dict:
    """Writes and stores one document's summary. A job item."""
    system, messages = prompt(repo, document)
    reply = complete(repo, generation(model), system, messages, purpose="summary")
    text = " ".join(reply.text.split())
    if not text:
        return {"item": document["filename"], "status": "failed", "code": "llm.empty_reply"}
    repo.store_summary(document["id"], model["model"], text)
    return {"item": document["filename"], "status": "done"}


def fingerprint(repo, doc_ids: list[int]) -> str:
    """Which summaries routing reads for `doc_ids`: two runs with the same fingerprint routed alike."""
    found = repo.document_summaries()
    listed = [[doc_id, found.get(doc_id)] for doc_id in sorted(doc_ids)]
    return hashlib.sha256(json.dumps(listed, ensure_ascii=False).encode()).hexdigest()[:16]


def route(repo, embedding_model: str, query_vector: np.ndarray, doc_ids: list[int], top_n: int) -> dict:
    """The `top_n` documents of `doc_ids` whose summary is nearest the question.

    Documents without a summary cannot be ranked, so they are always kept:
    routing never hides a document only because nobody summarised it yet.
    """
    found = repo.document_summaries()
    summarised = [d for d in doc_ids if d in found]
    missing = [d for d in doc_ids if d not in found]
    if len(summarised) <= top_n:
        return {"doc_ids": doc_ids, "chosen": summarised, "missing": missing, "routed": False}
    vectors, _ = cache.embed(repo, embedding_model, [found[d] for d in summarised], "document")
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    query = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
    order = np.argsort(-(unit @ query), kind="stable")[:top_n]
    chosen = [summarised[i] for i in order]
    return {"doc_ids": sorted(chosen + missing), "chosen": chosen, "missing": missing, "routed": True}
