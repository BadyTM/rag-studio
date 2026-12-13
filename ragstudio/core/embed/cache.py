"""Vectors cached by (embedding model incl. digest, sha256 of the exact text sent).

A text is embedded once per model, ever: the same chunk under two chunking
configurations, or the same question asked twice, costs one call. Vectors are
stored as float16; cosine similarity does not notice the difference.
"""

import hashlib

import numpy as np

from .. import ollama_api
from . import EmbedError, ollama, prefixes

BATCH = 32


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def model_row(repo, name: str) -> dict:
    """The embedding_models row for an installed Ollama model, created on first use."""
    try:
        installed = ollama_api.model(name)
    except ollama_api.OllamaUnavailable as error:
        raise EmbedError("ollama_down") from error
    if installed is None:
        raise EmbedError("model_not_installed", model=name)
    query_prefix, doc_prefix = prefixes(name)
    row = repo.embedding_model("ollama", installed["name"], installed["digest"], query_prefix, doc_prefix)
    return {**row, "context_length": installed["context_length"]}


def embed(repo, name: str, texts: list[str], kind: str = "document", on_progress=None) -> tuple[np.ndarray, int]:
    """Vectors for `texts` (float32, one row each) and how many had to be embedded now.

    `kind` picks the model's query or document prefix. `on_progress(done, total)`
    is called after each batch sent to the model.
    """
    model = model_row(repo, name)
    prefix = model["query_prefix"] if kind == "query" else model["doc_prefix"]
    strings = [prefix + text for text in texts]
    keys = [sha(s) for s in strings]
    found = repo.cached_vectors(model["id"], keys)

    missing = list(dict.fromkeys(k for k in keys if k not in found))
    by_key = dict(zip(keys, strings))
    for start in range(0, len(missing), BATCH):
        batch = missing[start:start + BATCH]
        vectors = ollama.embed(repo, model["name"], [by_key[k] for k in batch], model["context_length"])
        repo.store_vectors(model["id"], [(k, v.astype(np.float16).tobytes()) for k, v in zip(batch, vectors)],
                           dims=vectors.shape[1])
        found.update({k: v.astype(np.float16) for k, v in zip(batch, vectors)})
        if on_progress:
            on_progress(min(start + BATCH, len(missing)), len(missing))

    if not keys:
        return np.zeros((0, 0), dtype=np.float32), 0
    return np.stack([np.asarray(found[k], dtype=np.float32) for k in keys]), len(missing)


def missing_count(repo, name: str, texts: list[str]) -> int:
    """How many of `texts` (documents) are not embedded yet, without embedding anything."""
    model = model_row(repo, name)
    keys = {sha(model["doc_prefix"] + text) for text in texts}
    return len(keys) - len(repo.cached_vectors(model["id"], list(keys)))
