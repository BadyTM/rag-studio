"""Ranking chunks for a question: dense cosine, BM25, fused, optionally diversified by MMR.

Everything is brute force over numpy arrays: at tens of thousands of chunks a
matrix-vector product takes milliseconds, and it is exact.
"""

import numpy as np

from .bm25 import Bm25


def _normalized(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def _minmax(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    return np.zeros_like(values) if high == low else (values - low) / (high - low)


def _ranks(values: np.ndarray) -> np.ndarray:
    """1 for the best; ties broken by position, as argsort is stable."""
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


# Fusing the rankings of several queries (multi-query, HyDE): reciprocal rank fusion with this k.
QUERY_RRF_K = 60


def rank(query: str, query_vector: np.ndarray | None, vectors: np.ndarray | None, bm25: Bm25 | None,
         params: dict, subset: list[int] | None = None,
         more: list[tuple[str, np.ndarray | None]] = ()) -> list[dict]:
    """Candidates best first: [{index, dense, bm25, score, used, reason}].

    `vectors` (normalized or not) has one row per chunk; `index` points into it.
    Returns the selected `top_k` (used=True) followed by up to 5 runners-up and
    any chunk cut by `min_score`, so the UI can show what just missed. With
    `subset` (chunk indices, from routing), only those chunks compete: fusion
    ranks and scales are computed among them. BM25 statistics stay library-wide.
    `more` are further (query, vector) pairs for the same question: each is ranked
    as `query` is, and the rankings are fused by RRF; `dense` and `bm25` are then
    the best any query reached, and `min_score` applies to that.
    """
    method = params["method"]
    count = len(vectors) if vectors is not None else len(bm25.counts)
    if count == 0:
        return []
    positions = np.arange(count) if subset is None else np.asarray(sorted(subset), dtype=np.int64)
    if subset is not None and not len(positions):
        return []
    unit = None if vectors is None else _normalized(vectors)
    dense, lexical, fused = _scores(query, query_vector, unit, bm25, params, positions)
    if more:
        fusion = 1.0 / (QUERY_RRF_K + _ranks(fused))
        for extra_query, extra_vector in more:
            d, b, f = _scores(extra_query, extra_vector, unit, bm25, params, positions)
            dense = None if dense is None else np.maximum(dense, d)
            lexical = None if lexical is None else np.maximum(lexical, b)
            fusion += 1.0 / (QUERY_RRF_K + _ranks(f))
        fused = fusion
    if subset is not None:
        vectors = None if vectors is None else vectors[positions]

    order = np.argsort(-fused, kind="stable")
    # 0 is "off", not "cosine of at least 0": a negative cosine is rare but real, and 0 promises to keep all.
    cutting = dense is not None and params["min_score"] != 0
    eligible = [int(i) for i in order if not cutting or dense[i] >= params["min_score"]]
    below = [int(i) for i in order[:params["top_k"]] if cutting and dense[i] < params["min_score"]]

    if params["mmr"] and vectors is not None:
        selected = _mmr(eligible[:params["fetch_k"]], fused, _normalized(vectors), params["mmr_lambda"], params["top_k"])
    else:
        selected = eligible[:params["top_k"]]
    runners_up = [i for i in eligible if i not in selected][:5]

    def row(i: int, used: bool, reason: str | None) -> dict:
        return {"index": int(positions[i]), "dense": None if dense is None else float(dense[i]),
                "bm25": None if lexical is None else float(lexical[i]), "score": float(fused[i]),
                "used": used, "reason": reason}

    return ([row(i, True, None) for i in selected] + [row(i, False, "runner_up") for i in runners_up]
            + [row(i, False, "below_threshold") for i in below])


def _scores(query: str, query_vector: np.ndarray | None, unit: np.ndarray | None, bm25: Bm25 | None,
            params: dict, positions: np.ndarray) -> tuple:
    """(dense, bm25, fused) for one query, over the chunks at `positions`."""
    method = params["method"]
    dense = (unit @ _normalized(query_vector))[positions] if method in ("dense", "hybrid") else None
    lexical = bm25.scores(query, params["k1"], params["b"])[positions] if method in ("bm25", "hybrid") else None
    if method == "dense":
        fused = dense.copy()
    elif method == "bm25":
        fused = lexical.copy()
    elif params["fusion"] == "rrf":
        k = params["rrf_k"]
        fused = 1.0 / (k + _ranks(dense)) + 1.0 / (k + _ranks(lexical))
    else:
        fused = params["alpha"] * _minmax(dense) + (1 - params["alpha"]) * _minmax(lexical)
    return dense, lexical, fused


def _mmr(candidates: list[int], relevance: np.ndarray, unit_vectors: np.ndarray, weight: float, k: int) -> list[int]:
    """Maximal marginal relevance: each next pick trades relevance against similarity to picks so far."""
    if not candidates:
        return []
    scores = _minmax(relevance[candidates])
    picked: list[int] = []
    remaining = list(range(len(candidates)))
    while remaining and len(picked) < k:
        if picked:
            chosen = unit_vectors[[candidates[p] for p in picked]]
            similarity = (unit_vectors[[candidates[r] for r in remaining]] @ chosen.T).max(axis=1)
        else:
            similarity = np.zeros(len(remaining))
        values = weight * scores[remaining] - (1 - weight) * similarity
        best = remaining[int(np.argmax(values))]
        picked.append(best)
        remaining.remove(best)
    return [candidates[p] for p in picked]
