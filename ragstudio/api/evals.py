"""Eval sets: generate, edit, split, choose the tuning corpus, score retrieval."""

import random

from fastapi import APIRouter, Request
from pydantic import BaseModel

from ..core import chat, evals, pipeline, playground, settings, text
from ..core.evals import generate, judge, score
from ..core.llm import BACKENDS
from . import ApiError

router = APIRouter()

SNIPPET_CHARS = 300


class GenerateBody(BaseModel):
    doc_ids: list[int]
    counts: dict[str, int]
    per_section: int = 2
    language: str = "document"
    generator: dict
    name: str | None = None
    set_id: int | None = None
    confirmed: bool = False


class QuestionBody(BaseModel):
    kind: str
    question: str
    answer: str = ""
    previous: dict | None = None
    split: str | None = None
    evidence: list[dict] = []


class CorpusBody(BaseModel):
    distractors: list[int]


class SplitBody(BaseModel):
    test_share: float = evals.TEST_SHARE


class QuestionSplitBody(BaseModel):
    split: str


class ScoreBody(BaseModel):
    config: dict | None = None
    split: str | None = None
    judge: dict | None = None      # {backend, model}: answer every question and grade the answers
    confirmed: bool = False


def _set_or_404(repo, set_id: int) -> dict:
    found = repo.eval_set(set_id)
    if found is None:
        raise ApiError(404, "eval_set_not_found")
    return found


def _question_or_404(repo, question_id: int) -> dict:
    found = repo.eval_questions(question_id=question_id)
    if not found:
        raise ApiError(404, "question_not_found")
    return found[0]


@router.get("/evals")
def list_sets(request: Request) -> dict:
    return {"sets": request.app.state.repo.eval_sets()}


@router.get("/evals/{set_id}")
def get_set(set_id: int, request: Request) -> dict:
    repo = request.app.state.repo
    found = _set_or_404(repo, set_id)
    roles = evals.corpus(repo, set_id)
    return {"set": found, "questions": repo.eval_questions(set_id),
            "corpus": [{"doc_id": doc_id, "role": role} for doc_id, role in sorted(roles.items())],
            "last_score": repo.last_score(set_id)}


@router.delete("/evals/{set_id}")
def delete_set(set_id: int, request: Request) -> dict:
    repo = request.app.state.repo
    _set_or_404(repo, set_id)
    if request.app.state.jobs.busy():
        raise ApiError(409, "job_running")
    repo.delete_eval_set(set_id)
    return {"deleted": set_id}


@router.put("/evals/{set_id}/corpus")
def set_corpus(set_id: int, body: CorpusBody, request: Request) -> dict:
    """Replaces the distractors; sources stay (they are where the questions come from)."""
    repo = request.app.state.repo
    _set_or_404(repo, set_id)
    known = {d["id"] for d in repo.documents()}
    sources = {doc_id for doc_id, role in evals.corpus(repo, set_id).items() if role == "source"}
    roles = {doc_id: "source" for doc_id, role in repo.eval_set_documents(set_id).items() if role == "source"}
    roles.update({doc_id: "distractor" for doc_id in body.distractors if doc_id in known and doc_id not in sources})
    repo.set_eval_set_documents(set_id, roles)
    return get_set(set_id, request)


@router.post("/evals/{set_id}/split")
def resplit(set_id: int, body: SplitBody, request: Request) -> dict:
    repo = request.app.state.repo
    _set_or_404(repo, set_id)
    if not 0 <= body.test_share <= 0.9:
        raise ApiError(422, "test_share_out_of_range")
    repo.set_eval_splits(evals.resplit(repo.eval_questions(set_id), body.test_share, random.randrange(1 << 30)))
    return get_set(set_id, request)


def _generation_request(repo, body: GenerateBody) -> list[dict]:
    if body.generator.get("backend") not in BACKENDS or not body.generator.get("model"):
        raise ApiError(422, "unknown_generator")
    if body.language not in generate.LANGUAGES:
        raise ApiError(422, "unknown_language")
    if not 1 <= body.per_section <= 10:
        raise ApiError(422, "per_section_out_of_range")
    if set(body.counts) - set(evals.KINDS) or any(not 0 <= n <= 500 for n in body.counts.values()):
        raise ApiError(422, "bad_counts")
    known = {d["id"] for d in repo.documents()}
    if not body.doc_ids or set(body.doc_ids) - known:
        raise ApiError(422, "no_documents")
    tasks = generate.plan(repo, body.doc_ids, body.counts, body.per_section)
    if not tasks:
        raise ApiError(422, "nothing_to_generate")
    return tasks


@router.post("/evals/estimate")
def estimate(body: GenerateBody, request: Request) -> dict:
    repo = request.app.state.repo
    return generate.estimate(repo, _generation_request(repo, body), body.generator, body.language)


@router.post("/evals/generate")
def start_generation(body: GenerateBody, request: Request) -> dict:
    """Creates a set (or adds to one) and generates its questions as a job.

    On the Claude API this spends money, so it is refused until the user saw the estimate.
    """
    repo = request.app.state.repo
    tasks = _generation_request(repo, body)
    generator = {"backend": body.generator["backend"], "model": body.generator["model"]}
    if generator["backend"] == "api" and not body.confirmed:
        raise ApiError(409, "confirm_required", estimate=generate.estimate(repo, tasks, generator, body.language))
    options = {"counts": body.counts, "per_section": body.per_section, "language": body.language}
    if body.set_id is None:
        seed = random.randrange(1 << 30)
        corpus = [(doc_id, "source") for doc_id in sorted(set(body.doc_ids))]
        corpus += [(doc_id, "distractor") for doc_id in evals.pick_distractors(repo, body.doc_ids, seed)]
        name = (body.name or "").strip() or ", ".join(
            d["filename"] for d in repo.documents() if d["id"] in body.doc_ids)[:120]
        set_id = repo.create_eval_set(name, generator, options, corpus)
    else:
        set_id = _set_or_404(repo, body.set_id)["id"]
        roles = repo.eval_set_documents(set_id)
        roles.update({doc_id: "source" for doc_id in body.doc_ids})
        repo.set_eval_set_documents(set_id, roles)
    jobs = request.app.state.jobs
    job = jobs.start("generate", tasks, run=lambda task: generate.run_task(repo, set_id, task, generator, body.language),
                     label=lambda task: task["sections"][0]["filename"])
    return {"set_id": set_id, "job": jobs.get(job.id)}


def _checked(repo, set_id: int, body: QuestionBody) -> dict:
    try:
        return evals.checked(repo, set_id, body.model_dump())
    except evals.EvalError as error:
        raise ApiError(422, error.code, **error.params) from error


@router.post("/evals/{set_id}/questions")
def add_question(set_id: int, body: QuestionBody, request: Request) -> dict:
    repo = request.app.state.repo
    _set_or_404(repo, set_id)
    question = {**_checked(repo, set_id, body), "status": "validated", "model": None}
    [question_id] = repo.add_eval_questions(set_id, [question])
    return {"question": _question_or_404(repo, question_id)}


@router.put("/evals/questions/{question_id}")
def edit_question(question_id: int, body: QuestionBody, request: Request) -> dict:
    repo = request.app.state.repo
    current = _question_or_404(repo, question_id)
    question = {**_checked(repo, current["set_id"], body), "status": "edited"}
    repo.update_eval_question(question_id, question)
    return {"question": _question_or_404(repo, question_id)}


@router.put("/evals/questions/{question_id}/split")
def move_question(question_id: int, body: QuestionSplitBody, request: Request) -> dict:
    """Moves a question between train and test; its content and status stay."""
    repo = request.app.state.repo
    _question_or_404(repo, question_id)
    if body.split not in evals.SPLITS:
        raise ApiError(422, "unknown_split")
    repo.set_eval_splits({question_id: body.split})
    return {"question": _question_or_404(repo, question_id)}


@router.delete("/evals/questions/{question_id}")
def delete_question(question_id: int, request: Request) -> dict:
    repo = request.app.state.repo
    _question_or_404(repo, question_id)
    repo.delete_eval_question(question_id)
    return {"deleted": question_id}


@router.get("/evals/questions/{question_id}/evidence")
def evidence(question_id: int, request: Request) -> dict:
    """Each piece of evidence in its surroundings, from the raw text (the quote itself, verbatim)."""
    repo = request.app.state.repo
    question = _question_or_404(repo, question_id)
    shown = []
    for item in question["evidence"]:
        if item["raw_start"] is None:
            shown.append({**item, "before": "", "text": "", "after": ""})
            continue
        raw = text.symbols(repo.document_text(item["doc_id"]))
        start, end = item["raw_start"], item["raw_end"]
        shown.append({**item, "before": raw[max(0, start - SNIPPET_CHARS):start], "text": raw[start:end],
                      "after": raw[end:end + SNIPPET_CHARS]})
    return {"evidence": shown}


@router.post("/evals/{set_id}/score/estimate")
def score_estimate(set_id: int, body: ScoreBody, request: Request) -> dict:
    """The model calls scoring would make (rewrites; answers and verdicts with a judge) and their cost."""
    repo = request.app.state.repo
    _set_or_404(repo, set_id)
    try:
        config = pipeline.normalize(body.config)
        settings.validate("models.judge", body.judge)
    except pipeline.ConfigError as error:
        raise ApiError(422, f"config.{error.code}", **error.params) from error
    except settings.InvalidSetting as error:
        raise ApiError(422, "bad_judge") from error
    questions = score.scorable(repo.eval_questions(set_id), body.split, bool(body.judge))
    return {"questions": len(questions), **judge.plan(repo, [config], questions, body.judge)}


@router.post("/evals/{set_id}/score")
def score_set(set_id: int, body: ScoreBody, request: Request) -> dict:
    """Retrieval metrics for a configuration over the set's tuning corpus, as a job with a summary;
    with a judge, the answers are written and graded too (which may cost money: confirmed first)."""
    repo = request.app.state.repo
    _set_or_404(repo, set_id)
    try:
        config = pipeline.normalize(body.config)
    except pipeline.ConfigError as error:
        raise ApiError(422, f"config.{error.code}", **error.params) from error
    if body.split not in (None, *evals.SPLITS):
        raise ApiError(422, "unknown_split")
    try:
        settings.validate("models.judge", body.judge)
    except settings.InvalidSetting as error:
        raise ApiError(422, "bad_judge") from error
    judge_model = {"backend": body.judge["backend"], "model": body.judge["model"]} if body.judge else None
    questions = score.scorable(repo.eval_questions(set_id), body.split, bool(judge_model))
    if not questions:
        raise ApiError(409, "nothing_to_score")
    if not body.confirmed:
        plan = judge.plan(repo, [config], questions, judge_model)
        if plan["paid"]:
            raise ApiError(409, "confirm_required", estimate=plan)
    corpus = sorted(evals.corpus(repo, set_id))
    try:
        space = playground.space(repo, config, corpus)
    except playground.PipelineError as error:
        raise ApiError(409, error.code, **error.params) from error

    rewriter = chat.condense_generation(repo.settings(), config)

    def run(question: dict) -> dict:
        try:
            return score.score_question(repo, config, space, question, rewriter, judge_model)
        except playground.PipelineError as error:
            return {"item": question["question"][:80], "status": "failed", "question_id": question["id"], "code": error.code}

    def summarize(results: list[dict]) -> dict:
        summary = {**score.summarize(results, config["retrieval"]["top_k"]), "split": body.split,
                   "corpus": len(corpus), "judge": judge_model, "chunks": len(space["chunks"])}
        # Kept, so the set's last score is still there after a restart.
        repo.store_score(set_id, {"split": body.split or "all", "config": config, "summary": summary,
                                  "results": results})
        return summary

    jobs = request.app.state.jobs
    job = jobs.start("score", questions, run=run, label=lambda q: q["question"][:80], summarize=summarize)
    return {"job": jobs.get(job.id)}
