"""Eval sets: questions with verbatim evidence, and what retrieval finds for them.

A question is `validated` when every quote of its evidence was found in its
document's raw text, `edited` when a person changed it (and it validated
again), `rejected` when a generated quote was not found. Rejected questions are
kept to show what the generator got wrong; nothing ever scores them.
"""

import hashlib
import random
from functools import lru_cache

from .. import library
from .validate import Matchable, locate, matchable

KINDS = ("factual", "multi_hop", "unanswerable", "follow_up")
SPLITS = ("train", "test")
TEST_SHARE = 0.3
MAX_DISTRACTORS = 10


class EvalError(Exception):
    """A question or request that cannot be accepted. `code` is translated by the frontend."""

    def __init__(self, code: str, **params):
        super().__init__(code)
        self.code = code
        self.params = params


@lru_cache(maxsize=8)
def _document(repo_path: str, doc_id: int, length: int, repo) -> Matchable:
    return matchable(repo.document_text(doc_id))


def document_matchable(repo, doc_id: int) -> Matchable:
    """A document's raw text in matching form, cached (raw text never changes)."""
    raw = repo.document_text(doc_id)
    return _document(str(repo.path), doc_id, len(raw), repo)


def place(repo, doc_id: int, quote: str, pages: list[dict] | None = None) -> dict:
    """One piece of evidence: the quote with its raw span and page, or `code` saying why not."""
    found = locate(document_matchable(repo, doc_id), quote)
    if isinstance(found, str):
        return {"doc_id": doc_id, "quote": quote, "code": found}
    pages = pages if pages is not None else repo.document_pages(doc_id)
    start, end = found
    return {"doc_id": doc_id, "quote": quote, "raw_start": start, "raw_end": end,
            "page": library.page_of(pages, start)["page_no"]}


def split_of(set_id: int, question: str, test_share: float = TEST_SHARE) -> str:
    """A stable split for a new question: the same text always lands on the same side."""
    digest = hashlib.sha256(f"{set_id}\0{question}".encode()).digest()
    return "test" if int.from_bytes(digest[:4], "big") / 2**32 < test_share else "train"


def resplit(questions: list[dict], test_share: float, seed: int = 0) -> dict[int, str]:
    """An exact split, stratified by kind: each kind gets its share of test questions."""
    splits = {}
    rng = random.Random(seed)
    for kind in KINDS:
        ids = sorted(q["id"] for q in questions if q["kind"] == kind and q["status"] != "rejected")
        rng.shuffle(ids)
        tests = round(len(ids) * test_share)
        splits.update({question_id: "test" if n < tests else "train" for n, question_id in enumerate(ids)})
    return splits


def corpus(repo, set_id: int) -> dict[int, str]:
    """The tuning corpus: doc_id -> 'source' | 'distractor'.

    Sources are the documents asked for when generating plus every document a
    question's evidence is in; distractors are the other stored ones.
    """
    stored = repo.eval_set_documents(set_id)
    found = {doc_id: role for doc_id, role in stored.items()}
    for question in repo.eval_questions(set_id):
        if question["status"] != "rejected":
            for evidence in question["evidence"]:
                found[evidence["doc_id"]] = "source"
    return found


def pick_distractors(repo, sources: list[int], seed: int, limit: int = MAX_DISTRACTORS) -> list[int]:
    """Up to `limit` other library documents, chosen at random but reproducibly."""
    others = sorted(d["id"] for d in repo.documents() if d["id"] not in set(sources))
    random.Random(seed).shuffle(others)
    return sorted(others[:limit])


def checked(repo, set_id: int, body: dict) -> dict:
    """A question written or edited by hand, validated. Raises EvalError.

    `body`: {kind, question, answer, previous, split, evidence: [{doc_id, quote}]}.
    """
    kind = body.get("kind")
    if kind not in KINDS:
        raise EvalError("unknown_kind")
    question = (body.get("question") or "").strip()
    if not question:
        raise EvalError("empty_question")
    split = body.get("split") or split_of(set_id, question)
    if split not in SPLITS:
        raise EvalError("unknown_split")
    previous = body.get("previous") if kind == "follow_up" else None
    if kind == "follow_up" and not (previous and (previous.get("question") or "").strip()):
        raise EvalError("follow_up_needs_previous")
    evidence = [] if kind == "unanswerable" else body.get("evidence") or []
    if kind != "unanswerable" and not evidence:
        raise EvalError("evidence_missing")
    placed = []
    known = {d["id"] for d in repo.documents()}
    for index, item in enumerate(evidence):
        if item.get("doc_id") not in known:
            raise EvalError("unknown_document", index=index)
        found = place(repo, item["doc_id"], item.get("quote") or "")
        if "code" in found:
            raise EvalError(found["code"], index=index)
        placed.append(found)
    return {"kind": kind, "question": question, "answer": (body.get("answer") or "").strip(),
            "previous": previous, "split": split, "evidence": placed}
