"""Embeddings from a local model through Ollama's /api/embed."""

import time

import httpx
import numpy as np

from .. import ollama_api
from . import EmbedError

PROVIDER = BACKEND = "ollama"
MAX_NUM_CTX = 8192


def embed(repo, model: str, texts: list[str], context_length: int | None) -> np.ndarray:
    """float32 [len(texts), dims]. `num_ctx` is always sent, and `truncate` is off, so
    a text too long for the model is an error rather than a silently shortened vector."""
    num_ctx = min(context_length or MAX_NUM_CTX, MAX_NUM_CTX)
    body = {"model": model, "input": texts, "truncate": False, "options": {"num_ctx": num_ctx}}
    started = time.perf_counter()

    def fail(code: str, **params) -> EmbedError:
        repo.log_usage(provider=PROVIDER, backend=BACKEND, model=model, purpose="embed",
                       latency_ms=round((time.perf_counter() - started) * 1000), error=code)
        return EmbedError(code, **params)

    try:
        data = ollama_api.request("POST", "/api/embed", json=body)
    except ollama_api.OllamaUnavailable:
        raise fail("ollama_down")
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 404:
            # Removed since the installed list was last asked for (ollama_api.TAGS_SECONDS).
            ollama_api.forget()
            raise fail("model_not_installed", model=model)
        raise fail("ollama_error", detail=error.response.text[:300])
    vectors = np.asarray(data.get("embeddings") or [], dtype=np.float32)
    if vectors.shape[0] != len(texts):
        raise fail("ollama_error", detail="wrong number of vectors")
    repo.log_usage(provider=PROVIDER, backend=BACKEND, model=model, purpose="embed",
                   input_tokens=data.get("prompt_eval_count", 0) or 0,
                   latency_ms=round((time.perf_counter() - started) * 1000))
    return vectors
