"""Retrieval metrics for an eval set under one configuration.

Relevance is span overlap: a retrieved chunk is relevant
when its raw span overlaps a question's evidence span in the same document.
No model is asked, so scoring is free; dense methods embed each question once
(cached).

Per question, at k = the configuration's top_k:
- doc_hit      share of the evidence documents among the retrieved chunks' documents
- hit          1 if any retrieved chunk is relevant
- recall       share of evidence characters the retrieved chunks cover
- mrr          1 / rank of the first relevant chunk (0 if none)
- ndcg         binary-gain nDCG@k; the ideal ranks every relevant chunk of the corpus first
- precision    evidence characters / characters in the assembled context
- wasted       tokens of context sources that overlap no evidence
- context      tokens of the assembled context
- latency_ms   embedding the question + ranking

Unanswerable questions have no evidence and no retrieval metrics. With a judge,
the answers are graded too (judge.py) and unanswerable questions count for refusal.
Follow-ups are searched as rewritten to stand alone, the way Ask mode searches them.
"""

import math
import time

import numpy as np

from .. import chat, playground
from ..llm import Generation, LlmError
from . import judge

METRICS = ("doc_hit", "hit", "recall", "mrr", "ndcg", "precision", "wasted", "context", "latency_ms")
ALL_METRICS = METRICS + judge.METRICS
BOOTSTRAP_SAMPLES = 2000
CONFIDENCE = 0.95


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _covered(spans: list[tuple[int, int]]) -> int:
    """Characters in the union of spans."""
    total, end = 0, -1
    for start, stop in sorted(spans):
        if stop <= end:
            continue
        total += stop - max(start, end)
        end = stop
    return total


def _relevant(chunk: dict, evidence: list[dict]) -> bool:
    return any(chunk["doc_id"] == e["doc_id"] and _overlap((chunk["raw_start"], chunk["raw_end"]),
                                                           (e["raw_start"], e["raw_end"])) for e in evidence)


def _evidence_covered(pieces: list[dict], evidence: list[dict]) -> int:
    """Evidence characters inside any of `pieces` (chunks or sources)."""
    covered = 0
    for e in evidence:
        span = (e["raw_start"], e["raw_end"])
        parts = [(max(p["raw_start"], span[0]), min(p["raw_end"], span[1])) for p in pieces
                 if p["doc_id"] == e["doc_id"] and _overlap((p["raw_start"], p["raw_end"]), span)]
        covered += _covered(parts)
    return covered


def metrics(evidence: list[dict], retrieved: list[dict], sources: list[dict], corpus_chunks: list[dict]) -> dict:
    """The retrieval metrics of one question. `retrieved` are the used chunks, best first;
    `sources` the assembled context (each with `tokens_per_char`); `corpus_chunks` everything searched."""
    relevant = [_relevant(c, evidence) for c in retrieved]
    evidence_docs = {e["doc_id"] for e in evidence}
    evidence_chars = sum(e["raw_end"] - e["raw_start"] for e in evidence) or 1
    first = next((rank for rank, hit in enumerate(relevant, 1) if hit), None)
    dcg = sum(1 / math.log2(rank + 1) for rank, hit in enumerate(relevant, 1) if hit)
    ideal_count = min(len(retrieved), sum(1 for c in corpus_chunks if _relevant(c, evidence)))
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))

    context_tokens = sum(round(len(s["body"]) * s["tokens_per_char"]) for s in sources)
    wasted = sum(round(len(s["body"]) * s["tokens_per_char"]) for s in sources if not _relevant(s, evidence))
    context_chars = sum(s["raw_end"] - s["raw_start"] for s in sources)
    return {
        "doc_hit": len(evidence_docs & {c["doc_id"] for c in retrieved}) / len(evidence_docs),
        "hit": 1.0 if first else 0.0,
        "recall": min(1.0, _evidence_covered(retrieved, evidence) / evidence_chars),
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
        "precision": _evidence_covered(sources, evidence) / context_chars if context_chars else 0.0,
        "wasted": wasted,
        "context": context_tokens,
    }


def score_question(repo, config: dict, space: dict, question: dict, rewriter: Generation | None = None,
                   judge_model: dict | None = None) -> dict:
    """Retrieves for one question and measures it; with `judge_model`, also answers it and has the
    answer graded. A follow-up is first rewritten by `rewriter` to stand alone, as Ask mode does
    (and, as there, not when the configuration keeps no history turns), cached per rewriting
    model. A job item; model failures make it a failed item."""
    asked = question["question"]
    try:
        if (question["kind"] == "follow_up" and question.get("previous") and rewriter is not None
                and chat.condenses(config)):
            previous = question["previous"]
            asked = chat.rewrite(repo, rewriter, [(previous["question"], previous.get("answer") or "")], asked)
        started = time.perf_counter()
        ranked = playground.search(repo, config, space, asked, [])
        latency = round((time.perf_counter() - started) * 1000)
        retrieved = [space["chunks"][row["index"]] for row in ranked if row["used"]]
        sources, _ = playground.sources_of(config, space, ranked)
        if question["evidence"]:
            found = metrics(question["evidence"], retrieved, sources, space["chunks"])
        else:     # unanswerable: nothing to find, only the context size means anything
            found = {name: None for name in METRICS} | {
                "context": sum(round(len(s["body"]) * s["tokens_per_char"]) for s in sources)}
        judged = judge.evaluate(repo, config, space, ranked, question, asked, judge_model) if judge_model else {}
    except LlmError as error:
        return {"item": question["question"][:80], "status": "failed", "question_id": question["id"], "code": f"llm.{error.code}"}
    except judge.JudgeError as error:
        return {"item": question["question"][:80], "status": "failed", "question_id": question["id"], "code": error.code}
    return {"item": question["question"][:80], "status": "done", "question_id": question["id"],
            "kind": question["kind"], **found, "latency_ms": latency, **judged,
            "asked": asked if asked != question["question"] else None,
            "top": [{"doc_id": c["doc_id"], "page": c["page"]} for c in retrieved[:3]]}


def scorable(questions: list[dict], split: str | None, judged: bool = False) -> list[dict]:
    """Questions that can be scored: validated or edited, in the split, with evidence; unanswerable
    ones too when answers are judged (whether the answer refuses is what they measure)."""
    return [q for q in questions if q["status"] != "rejected" and (split is None or q["split"] == split)
            and ((judged and q["kind"] == "unanswerable")
                 or (q["kind"] != "unanswerable" and q["evidence"]
                     and all(e["raw_start"] is not None for e in q["evidence"])))]


def interval(values: list[float], samples: int = BOOTSTRAP_SAMPLES, seed: int = 0) -> dict:
    """Mean with a percentile bootstrap confidence interval."""
    data = np.asarray(values, dtype=np.float64)
    if len(data) == 0:
        return {"mean": None, "low": None, "high": None}
    if len(data) == 1:
        return {"mean": float(data[0]), "low": float(data[0]), "high": float(data[0])}
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, len(data), size=(samples, len(data)))].mean(axis=1)
    tail = (1 - CONFIDENCE) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return {"mean": float(data.mean()), "low": float(low), "high": float(high)}


def _intervals(rows: list[dict]) -> dict:
    """Each metric over the questions it applies to (None marks one it does not)."""
    return {name: {**interval([r[name] for r in rows if r.get(name) is not None]),
                   "n": sum(1 for r in rows if r.get(name) is not None)} for name in ALL_METRICS}


def summarize(results: list[dict], k: int | None = None) -> dict:
    """Every metric with its confidence interval, overall and per kind. Judged metrics have a
    mean only when the answers were judged."""
    done = [r for r in results if r.get("status") == "done"]
    summary = {"n": len(done), "failed": len(results) - len(done), "k": k,
               "metrics": _intervals(done), "by_kind": {}}
    for kind in sorted({r["kind"] for r in done}):
        rows = [r for r in done if r["kind"] == kind]
        summary["by_kind"][kind] = {"n": len(rows), "metrics": _intervals(rows)}
    return summary
