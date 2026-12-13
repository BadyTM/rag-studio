"""The Playground: build an index for a configuration, then run a question through it."""

from fastapi import APIRouter, Request
from pydantic import BaseModel

from ..core import index, pipeline, playground
from . import ApiError

router = APIRouter()


class ConfigBody(BaseModel):
    config: dict | None = None


class RunBody(ConfigBody):
    question: str
    doc_ids: list[int] | None = None
    confirmed: bool = False


def _config(body: ConfigBody) -> dict:
    try:
        return pipeline.normalize(body.config)
    except pipeline.ConfigError as error:
        raise ApiError(422, f"config.{error.code}", **error.params)


@router.get("/pipeline/defaults")
def defaults(request: Request) -> dict:
    """The default configuration, with the model slots chosen on the Models screen."""
    config = pipeline.defaults()
    settings = request.app.state.repo.settings()
    if settings["models.embedding"]:
        config["embedding"]["model"] = settings["models.embedding"]
    if settings["models.answer"]:
        config["generation"].update(settings["models.answer"])
    return config


@router.post("/index/status")
def index_status(body: ConfigBody, request: Request) -> dict:
    return index.status(request.app.state.repo, _config(body))


@router.post("/index/build")
def index_build(body: ConfigBody, request: Request) -> dict:
    """Chunks and embeds every document not done yet for this configuration, as a job."""
    config = _config(body)
    repo = request.app.state.repo
    set_id = index.chunk_set_id(repo, config)
    jobs = request.app.state.jobs
    job = jobs.start("index", repo.documents(), run=lambda document: index.build_document(repo, config, set_id, document),
                     label=lambda document: document["filename"])
    return {"job": jobs.get(job.id)}


def _question(body: RunBody) -> str:
    question = body.question.strip()
    if not question:
        raise ApiError(422, "empty_question")
    if body.doc_ids is not None and not body.doc_ids:
        raise ApiError(422, "no_documents")
    return question


@router.post("/playground/estimate")
def estimate(body: RunBody, request: Request) -> dict:
    try:
        with request.app.state.jobs.reading():
            return playground.estimate(request.app.state.repo, _config(body), _question(body), body.doc_ids)
    except playground.PipelineError as error:
        raise ApiError(409, error.code, **error.params)


@router.post("/playground/run")
def run(body: RunBody, request: Request) -> dict:
    try:
        with request.app.state.jobs.reading():
            return playground.run(request.app.state.repo, _config(body), _question(body), body.doc_ids, body.confirmed)
    except playground.NeedsConfirmation as needed:
        raise ApiError(409, "confirm_required", estimate=needed.estimate)
    except playground.PipelineError as error:
        raise ApiError(409, error.code, **error.params)
