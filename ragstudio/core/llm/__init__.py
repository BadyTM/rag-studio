"""Language models: every call to one goes through this package.

Three backends behind one function, `complete`:

- `api`     the Claude API through the anthropic SDK, billed per token;
- `cli`     the Claude Code CLI, on a subscription (logged as API-equivalent $);
- `ollama`  a local model, $0, with `num_ctx` always sent.

Each call is logged to usage_log by the backend, so every token and dollar
total the UI shows is a query over that table.
"""

import json
import re
from dataclasses import dataclass, field

BACKENDS = ("api", "cli", "ollama")

# Current Claude models think before they write, and on the API the thinking counts against
# `max_tokens` (on Opus it cannot be switched off). A budget sized for the reply alone can be
# spent before any text comes, so the calls the app makes for itself (rewrites, rerank,
# summaries, judging) ask for low effort or get this much more room on the API.
THINKING_ROOM = 2048
HELPER_EFFORT = "low"


def output_room(backend: str, max_tokens: int) -> int:
    """`max_tokens` for a reply of up to `max_tokens` tokens: with room to think first on the API."""
    return max_tokens + THINKING_ROOM if backend == "api" else max_tokens

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def json_object(text: str) -> dict:
    """The JSON object in a model reply, code fences and talk around it ignored.
    Raises ValueError when there is none."""
    cleaned = _FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object")
    # strict=False: a quote copied across a line break carries a raw newline inside its string.
    found = json.loads(cleaned[start:end + 1], strict=False)
    if not isinstance(found, dict):
        raise ValueError("not a JSON object")
    return found


class LlmError(Exception):
    """A model call that failed. `code` is translated by the frontend."""

    def __init__(self, code: str, **params):
        super().__init__(code)
        self.code = code
        self.params = params


@dataclass
class Reply:
    text: str
    backend: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0           # actually paid
    api_equiv_usd: float = 0.0      # what the API would have charged
    latency_ms: int = 0
    stop_reason: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Generation:
    """How to call a model: which one, and the knobs its backend has."""
    backend: str
    model: str
    max_tokens: int = 4096
    effort: str | None = None          # Claude: low | medium | high | xhigh | max
    num_ctx: int = 8192                # Ollama: the context window, always sent
    temperature: float | None = None   # Ollama only; the Claude API no longer takes it


def complete(repo, generation: Generation, system: str, messages: list[dict], purpose: str,
             on_text=None) -> Reply:
    """One model call. `messages` are {"role": "user"|"assistant", "content": str}.

    With `on_text`, the reply streams: `on_text(piece)` is called with each piece of
    text as it arrives, and returning False stops the call. The Reply then holds what
    was written so far, with `stop_reason` "stopped".
    """
    if generation.backend == "api":
        from . import claude_api
        return claude_api.complete(repo, generation, system, messages, purpose, on_text)
    if generation.backend == "cli":
        from . import claude_cli
        return claude_cli.complete(repo, generation, system, messages, purpose, on_text)
    if generation.backend == "ollama":
        from . import ollama
        return ollama.complete(repo, generation, system, messages, purpose, on_text)
    raise LlmError("unknown_backend", backend=generation.backend)
