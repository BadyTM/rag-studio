"""How many tokens a text is, without calling a model for every chunk.

Each document has a characters-per-token ratio. Until it is measured, the
ratio is a guess from the document's language: Czech, with its longer and
inflected words, takes more tokens per character than English. Measuring
sends the document's cleaned text to Claude's token counter once (free) and
keeps the result per document and model, since every model family counts
differently.
"""

from .llm import claude_api

COUNT_MODEL = "claude-opus-5-5"

_FALLBACK = {"en": 4.0, "cs": 3.0}
_FALLBACK_OTHER = 3.5

# A document up to this size is counted whole; a longer one by evenly spaced
# windows adding up to it. Either way one request, well inside the context window.
SAMPLE_CHARS = 200_000
_WINDOWS = 5


def fallback_ratio(language: str | None) -> float:
    return _FALLBACK.get(language, _FALLBACK_OTHER)


def ratio(repo, document: dict) -> dict:
    """{chars_per_token, source: 'measured' | 'estimate', model, measured_at} for a document."""
    measured = repo.token_calibrations(document["id"])
    if measured:
        newest = measured[0]
        return {"chars_per_token": newest["chars"] / newest["tokens"], "source": "measured",
                "model": newest["model"], "measured_at": newest["measured_at"]}
    return {"chars_per_token": fallback_ratio(document["language"]), "source": "estimate",
            "model": None, "measured_at": None}


def estimate(chars: int, chars_per_token: float) -> int:
    return round(chars / chars_per_token)


def sample(content: str, limit: int = SAMPLE_CHARS) -> str:
    """The text to measure: all of it, or evenly spaced windows cut at spaces."""
    if len(content) <= limit:
        return content
    width = limit // _WINDOWS
    step = (len(content) - width) / (_WINDOWS - 1)
    parts = []
    for index in range(_WINDOWS):
        start = round(index * step)
        end = start + width
        # Whole words at both ends, so the windows do not count split words.
        start = content.find(" ", start) + 1 if index else 0
        cut = content.rfind(" ", start, end)
        parts.append(content[start:cut if cut > start else end])
    return "\n\n".join(parts)


def calibrate(repo, document: dict, content: str, model: str = COUNT_MODEL) -> dict:
    """Measures a document's cleaned text with Claude's token counter and stores the ratio.

    A message carries a few tokens of its own; counting a one-character
    message alongside tells how many, and they are taken off.
    """
    measured = sample(content)
    if not measured.strip():
        raise ValueError("nothing to measure")
    overhead = claude_api.count_tokens(repo, model, ".", purpose="calibrate") - 1
    tokens = claude_api.count_tokens(repo, model, measured, purpose="calibrate") - overhead
    repo.set_token_calibration(document["id"], model, len(measured), max(tokens, 1))
    return ratio(repo, document)

