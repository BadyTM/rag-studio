"""The Claude API through the `anthropic` SDK, imported on first use."""

import logging
import threading
import time

from .. import keys, pricing
from . import Generation, LlmError, Reply

PROVIDER, BACKEND = "anthropic", "api"

log = logging.getLogger(__name__)


# The SDK client for a key, kept: making one loads TLS certificates (about a quarter of a
# second), and a scoring job calls once per question. The client is safe to share between
# threads; a key changed in Settings simply gets a client of its own. Without a key the SDK
# finds its own credentials (an `ant auth login` profile), which may appear while the app
# runs, so that client is made fresh each time.
_clients: dict[str, object] = {}
_lock = threading.Lock()


def _client():
    try:
        import anthropic
    except ImportError as error:
        raise LlmError("anthropic_missing") from error
    key = keys.anthropic_key()
    if not key:
        try:
            return anthropic.Anthropic(max_retries=2)
        except anthropic.AnthropicError as error:
            raise LlmError("no_credentials") from error
    with _lock:
        if key not in _clients:
            try:
                client = anthropic.Anthropic(api_key=key, max_retries=2)
            except anthropic.AnthropicError as error:
                raise LlmError("no_credentials") from error
            _clients.clear()           # an old key's client is not needed again
            _clients[key] = client
        return _clients[key]


def _error_code(error: Exception) -> str:
    import anthropic

    if isinstance(error, anthropic.AuthenticationError):
        return "auth_failed"
    if isinstance(error, anthropic.PermissionDeniedError):
        return "permission_denied"
    if isinstance(error, anthropic.NotFoundError):
        return "model_not_found"
    if isinstance(error, anthropic.RateLimitError):
        return "rate_limited"
    if isinstance(error, anthropic.BadRequestError):
        return "bad_request"
    if isinstance(error, anthropic.APIConnectionError):
        return "connection_failed"
    if isinstance(error, anthropic.APIStatusError):
        return "api_error"
    if isinstance(error, TypeError):
        # With no key, no ANTHROPIC_API_KEY and no `ant auth login` profile, the
        # client is created fine and the request raises TypeError("Could not
        # resolve authentication method ...").
        return "no_credentials"
    log.exception("unexpected error from the Claude API")
    return "unexpected"


def count_tokens(repo, model: str, text: str, purpose: str = "count_tokens") -> int:
    """Input tokens of one user message holding `text`. Free; logged with $0."""
    client = _client()
    started = time.perf_counter()
    try:
        result = client.messages.count_tokens(model=model, messages=[{"role": "user", "content": text}])
    except Exception as error:
        code = _error_code(error)
        repo.log_usage(provider=PROVIDER, backend=BACKEND, model=model, purpose=purpose,
                       latency_ms=round((time.perf_counter() - started) * 1000), error=code)
        raise LlmError(code) from error
    repo.log_usage(provider=PROVIDER, backend=BACKEND, model=model, purpose=purpose,
                   latency_ms=round((time.perf_counter() - started) * 1000))
    return result.input_tokens


def _elapsed(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def count_prompt(repo, model: str, system: str, messages: list[dict]) -> int:
    """Input tokens of a whole request, for a cost estimate before running it. Free."""
    client = _client()
    started = time.perf_counter()
    try:
        result = client.messages.count_tokens(model=model, system=system, messages=messages)
    except Exception as error:
        code = _error_code(error)
        repo.log_usage(provider=PROVIDER, backend=BACKEND, model=model, purpose="estimate",
                       latency_ms=_elapsed(started), error=code)
        raise LlmError(code) from error
    repo.log_usage(provider=PROVIDER, backend=BACKEND, model=model, purpose="estimate", latency_ms=_elapsed(started))
    return result.input_tokens


def complete(repo, generation: Generation, system: str, messages: list[dict], purpose: str,
             on_text=None) -> Reply:
    """One Messages API call. No temperature: the API no longer accepts it (2026-10-21).

    With `on_text`, the reply is streamed: `on_text(piece)` for each piece of text,
    returning False to stop; what was written so far is then the reply.

    No server-side fallback either: a refusal is reported as one, because a
    quietly substituted model would make a run say it measured a model it did not.
    A reply that ends at `max_tokens` before any text (all of it went on thinking)
    raises LlmError("thinking_budget").
    """
    client = _client()
    request = {"model": generation.model, "max_tokens": generation.max_tokens,
               "system": system, "messages": messages}
    if generation.effort:
        request["output_config"] = {"effort": generation.effort}
    started = time.perf_counter()
    tokens = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
    pieces: list[str] = []
    try:
        if on_text:
            text, stop_reason = _stream(client, request, on_text, tokens, pieces)
        else:
            response = client.messages.create(**request)
            usage = response.usage
            tokens = {"input_tokens": usage.input_tokens or 0, "output_tokens": usage.output_tokens or 0,
                      "cache_read_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
                      "cache_write_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0}
            text = "".join(block.text for block in response.content if block.type == "text")
            stop_reason = response.stop_reason
    except Exception as error:
        code = _error_code(error)
        # A stream that fails after it began was billed for its prompt and what it wrote so far.
        tokens["output_tokens"] = max(tokens["output_tokens"], round(len("".join(pieces)) / 4))
        spent = pricing.cost(generation.model, tokens["input_tokens"], tokens["output_tokens"],
                             tokens["cache_read_tokens"], tokens["cache_write_tokens"])
        repo.log_usage(provider=PROVIDER, backend=BACKEND, model=generation.model, purpose=purpose,
                       cost_usd=spent, api_equiv_usd=spent, latency_ms=_elapsed(started), error=code, **tokens)
        raise LlmError(code) from error

    dollars = pricing.cost(generation.model, tokens["input_tokens"], tokens["output_tokens"],
                           tokens["cache_read_tokens"], tokens["cache_write_tokens"])
    latency = _elapsed(started)
    refused = stop_reason == "refusal"
    # Thinking counts against max_tokens: a budget spent on it leaves no text at all. Read as a
    # reply, that would pass for "not found", an unreadable verdict or a rewrite that changed nothing.
    thought_out = stop_reason == "max_tokens" and not text.strip()
    error = "refused" if refused else "thinking_budget" if thought_out else None
    repo.log_usage(provider=PROVIDER, backend=BACKEND, model=generation.model, purpose=purpose,
                   cost_usd=dollars, api_equiv_usd=dollars, latency_ms=latency, error=error, **tokens)
    if refused:
        raise LlmError("refused")
    if thought_out:
        raise LlmError("thinking_budget", max_tokens=generation.max_tokens)
    reply = Reply(text=text, backend=BACKEND, model=generation.model, cost_usd=dollars, api_equiv_usd=dollars,
                  latency_ms=latency, stop_reason=stop_reason, **tokens)
    if stop_reason == "max_tokens":
        reply.warnings.append("max_tokens")
    return reply


def _stream(client, request: dict, on_text, tokens: dict, pieces: list[str]) -> tuple[str, str | None]:
    """(text, stop reason) of a streamed call; `tokens` and `pieces` fill as it goes, so a
    failure partway still knows what was spent. Stopped early, the output tokens are what
    the API reported so far or, if more, estimated from the text (4 chars each)."""
    stop_reason = None
    with client.messages.stream(**request) as stream:
        for event in stream:
            if event.type == "message_start":
                usage = event.message.usage
                tokens.update(input_tokens=usage.input_tokens or 0,
                              cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
                              cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0)
            elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                pieces.append(event.delta.text)
                if on_text(event.delta.text) is False:
                    stop_reason = "stopped"
                    break
            elif event.type == "message_delta":
                if event.usage and event.usage.output_tokens is not None:
                    tokens["output_tokens"] = event.usage.output_tokens
                stop_reason = event.delta.stop_reason or stop_reason
    text = "".join(pieces)
    if stop_reason == "stopped":
        tokens["output_tokens"] = max(tokens["output_tokens"], round(len(text) / 4))
    return text, stop_reason
