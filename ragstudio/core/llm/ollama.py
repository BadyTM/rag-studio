"""Local chat models through Ollama's /api/chat.

Ollama silently drops the start of a prompt longer than `num_ctx`, so
`num_ctx` is always sent, and a prompt that will not fit is refused before the
call instead.
"""

import json
import logging
import time

import httpx

from .. import ollama_api
from . import Generation, LlmError, Reply

PROVIDER = BACKEND = "ollama"
RETRY_SECONDS = 3

log = logging.getLogger(__name__)

# Conservative chars per token for the fit check: Czech runs near 3, English near 4.
_FIT_CHARS_PER_TOKEN = 3.0


def estimate_prompt_tokens(system: str, messages: list[dict]) -> int:
    chars = len(system) + sum(len(m["content"]) for m in messages)
    return round(chars / _FIT_CHARS_PER_TOKEN) + 8 * (len(messages) + 1)


def complete(repo, generation: Generation, system: str, messages: list[dict], purpose: str,
             on_text=None) -> Reply:
    prompt_tokens = estimate_prompt_tokens(system, messages)
    if prompt_tokens + generation.max_tokens > generation.num_ctx:
        raise LlmError("prompt_too_long", tokens=prompt_tokens, max_tokens=generation.max_tokens,
                       num_ctx=generation.num_ctx)
    started = time.perf_counter()

    def fail(code: str, **params) -> LlmError:
        repo.log_usage(provider=PROVIDER, backend=BACKEND, model=generation.model, purpose=purpose,
                       latency_ms=round((time.perf_counter() - started) * 1000), error=code)
        return LlmError(code, **params)

    try:
        installed = ollama_api.model(generation.model)
    except ollama_api.OllamaUnavailable:
        raise fail("ollama_down")
    if installed is None:
        raise fail("model_not_installed", model=generation.model)

    body = {
        "model": generation.model,
        "messages": [{"role": "system", "content": system}, *messages],
        "stream": on_text is not None,
        "options": {"num_ctx": generation.num_ctx, "num_predict": generation.max_tokens},
    }
    if generation.temperature is not None:
        body["options"]["temperature"] = generation.temperature
    if installed["thinking"]:
        # Thinking makes a local 8B model several times slower for little gain on
        # answering from given sources; effort turns it on.
        body["think"] = generation.effort in ("high", "xhigh", "max")

    # A server error is often passing: out of graphics memory, Ollama drops the model and
    # loads it again for the next request. So a call that was not streamed is tried once more.
    for attempt in range(2):
        try:
            data = _stream(body, on_text) if on_text else ollama_api.request("POST", "/api/chat", json=body)
            break
        except ollama_api.OllamaUnavailable:
            raise fail("ollama_down")
        except _StreamFailed as error:
            detail = str(error)
            if "out of memory" in detail.lower():
                raise fail("out_of_memory", model=generation.model)
            raise fail("ollama_error", detail=detail)
        except httpx.HTTPStatusError as error:
            detail = error.response.text[:300]
            if error.response.status_code == 404:
                # Removed since the installed list was last asked for (ollama_api.TAGS_SECONDS).
                ollama_api.forget()
                raise fail("model_not_installed", model=generation.model)
            if attempt == 0 and not on_text and error.response.status_code >= 500:
                log.warning("Ollama %s for %s, trying again: %s", error.response.status_code, purpose, detail)
                time.sleep(RETRY_SECONDS)
                continue
            if "out of memory" in detail.lower():
                raise fail("out_of_memory", model=generation.model)
            raise fail("ollama_error", detail=detail)
    latency = round((time.perf_counter() - started) * 1000)

    # A stopped stream never gets the final line with the counts: estimate the prompt.
    input_tokens = data.get("prompt_eval_count", 0) or (prompt_tokens if data.get("done_reason") == "stopped" else 0)
    output_tokens = data.get("eval_count", 0) or 0
    repo.log_usage(provider=PROVIDER, backend=BACKEND, model=generation.model, purpose=purpose,
                   input_tokens=input_tokens, output_tokens=output_tokens, latency_ms=latency)
    reply = Reply(text=(data.get("message") or {}).get("content", ""), backend=BACKEND, model=generation.model,
                  input_tokens=input_tokens, output_tokens=output_tokens, latency_ms=latency,
                  stop_reason=data.get("done_reason"))
    if input_tokens >= generation.num_ctx - 16:
        reply.warnings.append("context_full")      # the prompt may have been cut after all
    if data.get("done_reason") == "length":
        reply.warnings.append("max_tokens")
    return reply


class _StreamFailed(Exception):
    """Once a stream has begun, Ollama reports a failure (a crashed runner, no memory left)
    as a last line `{"error": ...}` with status 200."""


def _stream(body: dict, on_text) -> dict:
    """/api/chat streamed: `on_text(piece)` for each piece, returning False to stop.

    Returns what a non-streamed call would: the whole text, and the token counts
    from the final line (estimated from the text when the stream was stopped early).
    """
    pieces: list[str] = []
    last: dict = {}
    try:
        with ollama_api.client().stream("POST", "/api/chat", json=body) as response:
            if response.is_error:
                response.read()
                response.raise_for_status()
            for line in response.iter_lines():
                if not line.strip():
                    continue
                last = json.loads(line)
                if last.get("error"):
                    raise _StreamFailed(str(last["error"])[:300])
                piece = (last.get("message") or {}).get("content", "")
                if piece:
                    pieces.append(piece)
                    if on_text(piece) is False:
                        text = "".join(pieces)
                        return {"message": {"content": text}, "done_reason": "stopped",
                                "eval_count": round(len(text) / _FIT_CHARS_PER_TOKEN)}
    except httpx.TransportError as error:
        raise ollama_api.OllamaUnavailable(str(error)) from error
    return {**last, "message": {"content": "".join(pieces)}}
