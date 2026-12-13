"""Where the topic changes: the cut points of semantic chunking.

Each sentence is embedded (cached like every other text).
Between two neighbouring sentences the distance is 1 − cosine of the mean
vector of the sentence and the one before it against the next two, which
smooths over a single odd sentence. The text is cut after every sentence
whose distance is above the `breakpoint` percentile of all of them; the
chunker then still splits anything longer than the chunk size.
"""

import numpy as np

from . import chunking
from .embed import cache

MIN_SENTENCES = 5             # fewer leave at most one gap with two sentences on each side


def _spans(text: str) -> list[tuple[int, int]]:
    return [(s, e) for s, e in chunking.sentences(text) if text[s:e].strip()]


def embedded_sentences(text: str) -> list[str]:
    """The texts `breaks` embeds for `text` (none when it is too short to cut)."""
    spans = _spans(text)
    return [text[s:e].strip() for s, e in spans] if len(spans) >= MIN_SENTENCES else []


def breaks(repo, model: str, text: str, breakpoint: int) -> list[int]:
    """Positions in `text` (sentence ends) where the topic changes most. Raises EmbedError."""
    spans = _spans(text)
    if len(spans) < MIN_SENTENCES:
        return []
    vectors, _ = cache.embed(repo, model, [text[s:e].strip() for s, e in spans], "document")
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    # Only between sentences with two on each side: a window of one at either end would make
    # the first and last gaps look larger than they are.
    gaps = range(1, len(spans) - 2)
    distances = []
    for i in gaps:
        left, right = unit[i - 1:i + 1].mean(axis=0), unit[i + 1:i + 3].mean(axis=0)
        cosine = float(left @ right / max(np.linalg.norm(left) * np.linalg.norm(right), 1e-12))
        distances.append(1.0 - cosine)
    threshold = float(np.percentile(distances, breakpoint))
    return [spans[i][1] for i, distance in zip(gaps, distances) if distance > threshold]
