"""Ask mode: conversations, a streamed answer per question, and document summaries for routing."""

import json
import logging
import queue
import threading

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..core import chat, pipeline, playground, summaries
from ..core.llm import BACKENDS
from . import ApiError

router = APIRouter()
log = logging.getLogger(__name__)

# Labels for a conversation's configuration that are not an active config's own name.
SOURCES = ("playground", "defaults")

# stream id -> the event that stops it; set by POST /api/ask/stop (or when the client goes away).
_streams: dict[str, threading.Event] = {}


class ConversationBody(BaseModel):
    config: dict | None = None
    label: str | None = None
    doc_ids: list[int] | None = None


class EditBody(BaseModel):
    title: str | None = None
    config: dict | None = None
    label: str | None = None
    doc_ids: list[int] | None = None
    all_documents: bool = False
    generation: dict | None = None


class AskBody(BaseModel):
    question: str
    confirmed: bool = False
    stream_id: str | None = None


class StopBody(BaseModel):
    stream_id: str


class SummaryBody(BaseModel):
    doc_ids: list[int] | None = None
    confirmed: bool = False


def _conversation_or_404(repo, conversation_id: int) -> dict:
    found = repo.conversation(conversation_id)
    if found is None:
        raise ApiError(404, "conversation_not_found")
    return found


def _config(config: dict | None) -> dict:
    try:
        return pipeline.normalize(config)
    except pipeline.ConfigError as error:
        raise ApiError(422, f"config.{error.code}", **error.params) from error


def _doc_ids(repo, doc_ids: list[int] | None) -> list[int] | None:
    if doc_ids is None:
        return None
    known = {d["id"] for d in repo.documents()}
    chosen = sorted(set(doc_ids) & known)
    if not chosen:
        raise ApiError(422, "no_documents")
    return chosen


def _active_or_given(repo, body: ConversationBody) -> tuple[dict, str]:
    """The configuration a new conversation answers with: the one sent, else the active one, else defaults."""
    if body.config is not None:
        return _config(body.config), (body.label or "playground")[:200]
    active = repo.setting("pipeline.active")
    if active:
        return _config(active["config"]), active["label"]
    return pipeline.defaults(), "defaults"


@router.get("/conversations")
def list_conversations(request: Request, q: str | None = None) -> dict:
    return {"conversations": request.app.state.repo.conversations(q.strip() if q else None)}


@router.post("/conversations")
def create_conversation(body: ConversationBody, request: Request) -> dict:
    repo = request.app.state.repo
    config, label = _active_or_given(repo, body)
    conversation_id = repo.create_conversation("", config, label, _doc_ids(repo, body.doc_ids))
    return {"conversation": repo.conversation(conversation_id)}


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: int, request: Request) -> dict:
    repo = request.app.state.repo
    return {"conversation": _conversation_or_404(repo, conversation_id), "messages": repo.messages(conversation_id)}


@router.put("/conversations/{conversation_id}")
def edit_conversation(conversation_id: int, body: EditBody, request: Request) -> dict:
    """Title, configuration, document filter or answer model, for this conversation only."""
    repo = request.app.state.repo
    conversation = _conversation_or_404(repo, conversation_id)
    fields = {}
    if body.title is not None:
        fields["title"] = " ".join(body.title.split())[:120]
    config = _config(body.config) if body.config is not None else pipeline.normalize(conversation["config"])
    if body.config is not None:
        fields["config"], fields["label"] = config, (body.label or "playground")[:200]
    if body.generation is not None:
        backend, model = body.generation.get("backend"), body.generation.get("model")
        if backend not in BACKENDS or not isinstance(model, str) or not model.strip():
            raise ApiError(422, "bad_request")
        config["generation"].update(backend=backend, model=model.strip())
        fields["config"] = _config(config)
    if body.all_documents:
        fields["doc_ids"] = None
    elif body.doc_ids is not None:
        fields["doc_ids"] = _doc_ids(repo, body.doc_ids)
    if fields:
        repo.update_conversation(conversation_id, **fields)
    return {"conversation": repo.conversation(conversation_id)}


@router.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: int, request: Request) -> dict:
    repo = request.app.state.repo
    _conversation_or_404(repo, conversation_id)
    repo.delete_conversation(conversation_id)
    return {"deleted": conversation_id}


def _question(body: AskBody) -> str:
    question = body.question.strip()
    if not question:
        raise ApiError(422, "empty_question")
    return question


@router.post("/conversations/{conversation_id}/estimate")
def estimate(conversation_id: int, body: AskBody, request: Request) -> dict:
    repo = request.app.state.repo
    conversation = _conversation_or_404(repo, conversation_id)
    try:
        with request.app.state.jobs.reading():
            return chat.estimate(repo, conversation, _question(body))
    except playground.PipelineError as error:
        raise ApiError(409, error.code, **error.params) from error


@router.post("/conversations/{conversation_id}/ask")
def ask(conversation_id: int, body: AskBody, request: Request):
    """Streams the answer as newline-delimited JSON events:
    condensed · sources · delta (text as it is written) · done (the stored message) · error."""
    repo = request.app.state.repo
    conversation = _conversation_or_404(repo, conversation_id)
    question = _question(body)
    jobs = request.app.state.jobs
    jobs.begin_reading()                   # until the answer is stored: a delete waits
    try:
        if chat.needs_confirmation(repo, conversation) and not body.confirmed:
            raise ApiError(409, "confirm_required", estimate=chat.estimate(repo, conversation, question))
        # Refused before anything is stored: an index that is not built is not a failed answer.
        playground.space(repo, pipeline.normalize(conversation["config"]), conversation["doc_ids"])
    except playground.PipelineError as error:
        jobs.end_reading()
        raise ApiError(409, error.code, **error.params) from error
    except BaseException:
        jobs.end_reading()
        raise

    stop = threading.Event()
    if body.stream_id:
        _streams[body.stream_id] = stop
    events: queue.Queue = queue.Queue()

    def work() -> None:
        try:
            message = chat.ask(repo, conversation, question, events.put, stop.is_set)
            events.put({"type": "done", "message": message, "conversation": repo.conversation(conversation_id)})
        except Exception:
            log.exception("asking in conversation %s failed", conversation_id)
            events.put({"type": "error", "code": "unexpected"})
        finally:
            jobs.end_reading()
            events.put(None)

    threading.Thread(target=work, name="ask", daemon=True).start()

    def stream():
        try:
            while (event := events.get()) is not None:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            stop.set()                     # the client went away: stop the model too
            if body.stream_id:
                _streams.pop(body.stream_id, None)

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@router.post("/ask/stop")
def stop(body: StopBody) -> dict:
    found = _streams.get(body.stream_id)
    if found:
        found.set()
    return {"stopped": bool(found)}


# Summaries -----------------------------------------------------------------------

def _summary_model(repo) -> dict:
    """The summaries slot, else the answer slot, else the default answer model."""
    settings = repo.settings()
    default = pipeline.defaults()["generation"]
    return settings["models.summaries"] or settings["models.answer"] or {"backend": default["backend"],
                                                                          "model": default["model"]}


def _to_summarize(repo, doc_ids: list[int] | None) -> list[dict]:
    """The chosen documents, or every document without a summary yet."""
    documents = repo.documents()
    if doc_ids is not None:
        return [d for d in documents if d["id"] in set(doc_ids)]
    done = repo.document_summaries()
    return [d for d in documents if d["id"] not in done]


@router.get("/summaries")
def list_summaries(request: Request) -> dict:
    repo = request.app.state.repo
    return {"summaries": repo.document_summaries(with_details=True), "model": _summary_model(repo)}


@router.post("/summaries/estimate")
def summaries_estimate(body: SummaryBody, request: Request) -> dict:
    repo = request.app.state.repo
    documents = _to_summarize(repo, body.doc_ids)
    if not documents:
        raise ApiError(409, "nothing_to_summarize")
    try:
        return summaries.estimate(repo, documents, _summary_model(repo))
    except summaries.LlmError as error:
        raise ApiError(409, f"llm.{error.code}", **error.params) from error


@router.post("/summaries/build")
def summaries_build(body: SummaryBody, request: Request) -> dict:
    """Writes summaries as a job. The Claude API needs `confirmed`, after the estimate was shown."""
    repo = request.app.state.repo
    documents = _to_summarize(repo, body.doc_ids)
    if not documents:
        raise ApiError(409, "nothing_to_summarize")
    model = _summary_model(repo)
    if model["backend"] == "api" and not body.confirmed:
        try:
            estimate = summaries.estimate(repo, documents, model)
        except summaries.LlmError as error:
            raise ApiError(409, f"llm.{error.code}", **error.params) from error
        raise ApiError(409, "confirm_required", estimate=estimate)

    def run(document: dict) -> dict:
        try:
            return summaries.summarize(repo, document, model)
        except summaries.LlmError as error:
            return {"item": document["filename"], "status": "failed", "code": f"llm.{error.code}"}

    jobs = request.app.state.jobs
    job = jobs.start("summarize", documents, run=run, label=lambda d: d["filename"])
    return {"job": jobs.get(job.id)}
