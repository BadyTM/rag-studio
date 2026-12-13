"""The library: import, list, read, locate, render, remove."""

import shutil
import uuid
from collections import OrderedDict
from pathlib import Path

from fastapi import APIRouter, File, Request, Response, UploadFile

from .. import config
from ..core import library, text, tokens
from . import ApiError

router = APIRouter()

PAGE_SCALES = (1.0, 1.5, 2.0, 3.0)


def document_or_404(request: Request, doc_id: int) -> dict:
    document = request.app.state.repo.document(doc_id)
    if document is None:
        raise ApiError(404, "document_not_found", id=doc_id)
    return document


def _with_estimate(document: dict, measured: dict | None) -> dict:
    """Adds tokens_est: from the measured chars/token if there is one, else the language's guess."""
    if measured:
        per_token, source = measured["chars"] / measured["tokens"], "measured"
    else:
        per_token, source = tokens.fallback_ratio(document["language"]), "estimate"
    return {**document, "tokens_est": tokens.estimate(document["char_count"], per_token), "tokens_source": source}


def _newest_calibrations(repo) -> dict[int, dict]:
    newest: dict[int, dict] = {}
    for row in repo.token_calibrations():
        newest.setdefault(row["doc_id"], row)
    return newest


@router.get("/documents")
def list_documents(request: Request) -> dict:
    repo = request.app.state.repo
    measured = _newest_calibrations(repo)
    documents = [_with_estimate(d, measured.get(d["id"])) for d in repo.documents()]
    return {
        "documents": documents,
        "totals": {
            "documents": len(documents),
            "pages": sum(d["page_count"] for d in documents),
            "chars": sum(d["char_count"] for d in documents),
            "tokens_est": sum(d["tokens_est"] for d in documents),
        },
    }


@router.post("/documents")
def upload(request: Request, files: list[UploadFile] = File(...)) -> dict:
    """Saves the uploads and starts an import job; returns the job right away."""
    items, refused = [], []
    for upload_file in files:
        name = Path(upload_file.filename or "").name
        try:
            library.kind_of(name)
        except library.LibraryError as error:
            refused.append({"item": name, "status": "failed", "code": error.code})
            continue
        target = config.incoming_dir() / f"{uuid.uuid4().hex}{Path(name).suffix.lower()}"
        with open(target, "wb") as out:
            shutil.copyfileobj(upload_file.file, out)
        items.append((target, name))

    repo = request.app.state.repo
    job = request.app.state.jobs.start(
        "import", items,
        run=lambda item: library.import_file(item[0], item[1], repo),
        label=lambda item: item[1],
        results=refused,
    )
    return {"job": request.app.state.jobs.get(job.id)}


@router.get("/jobs")
def jobs(request: Request) -> dict:
    return {"jobs": request.app.state.jobs.snapshot()}


@router.post("/jobs/{job_id}/stop")
def stop_job(job_id: int, request: Request) -> dict:
    """Stops a job after its current model call; what it finished is kept, and starting it
    again (Build index, Resume) carries on from there."""
    if not request.app.state.jobs.stop(job_id):
        raise ApiError(409, "job_not_running")
    return {"job": request.app.state.jobs.get(job_id)}


@router.get("/documents/{doc_id}")
def get_document(doc_id: int, request: Request) -> dict:
    repo = request.app.state.repo
    document = _with_estimate(document_or_404(request, doc_id), _newest_calibrations(repo).get(doc_id))
    document["pages"] = repo.document_pages(doc_id)
    document["citing_questions"] = repo.citing_questions(doc_id)      # what removing it would reject
    return document


def derived_view(request: Request, doc_id: int, mode: str, headers: bool, dehyphenate: bool, whitespace: bool) -> text.Derived:
    """The derived text for a view, with a few recent ones kept in memory.

    Requests run on several threads at once, so the cache is only touched under its lock;
    cleaning a text (the slow part) happens outside it."""
    if mode not in ("raw", "clean"):
        raise ApiError(422, "bad_request")
    key = (doc_id, mode, headers, dehyphenate, whitespace)
    cache: OrderedDict = request.app.state.view_cache
    lock = request.app.state.view_cache_lock
    with lock:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    options = {"headers": headers, "dehyphenate": dehyphenate, "whitespace": whitespace}
    derived = library.view(request.app.state.repo, doc_id, mode, options)
    with lock:
        cache[key] = derived
        cache.move_to_end(key)
        while len(cache) > 6:
            cache.popitem(last=False)
    return derived


def forget_views(request: Request) -> None:
    with request.app.state.view_cache_lock:
        request.app.state.view_cache.clear()


@router.get("/documents/{doc_id}/text")
def document_text(doc_id: int, request: Request, view: str = "clean", headers: bool = True,
                  dehyphenate: bool = True, whitespace: bool = True) -> dict:
    document_or_404(request, doc_id)
    derived = derived_view(request, doc_id, view, headers, dehyphenate, whitespace)
    return {"text": derived.text}


@router.get("/documents/{doc_id}/locate")
def locate(doc_id: int, start: int, end: int, request: Request, view: str = "clean", headers: bool = True,
           dehyphenate: bool = True, whitespace: bool = True) -> dict:
    """Page and highlight boxes for characters [start, end) of a text view."""
    document = document_or_404(request, doc_id)
    derived = derived_view(request, doc_id, view, headers, dehyphenate, whitespace)
    raw_start, raw_end = derived.to_raw(start, end)
    return library.locate(request.app.state.repo, document, raw_start, raw_end)


@router.get("/documents/{doc_id}/locate-raw")
def locate_raw(doc_id: int, raw_start: int, raw_end: int, request: Request) -> dict:
    """Page and highlight boxes for a raw span, as stored on chunks and citations."""
    document = document_or_404(request, doc_id)
    length = document["char_count"]
    if not 0 <= raw_start <= raw_end <= length:
        raise ApiError(422, "bad_request")
    return library.locate(request.app.state.repo, document, raw_start, raw_end)


@router.get("/documents/{doc_id}/pages/{page_no}/image")
def page_image(doc_id: int, page_no: int, request: Request, scale: float = 1.5) -> Response:
    document = document_or_404(request, doc_id)
    if document["kind"] != "pdf" or not 1 <= page_no <= document["page_count"]:
        raise ApiError(404, "page_not_found", page=page_no)
    if scale not in PAGE_SCALES:
        raise ApiError(422, "bad_request")
    return Response(library.page_image(document, page_no, scale), media_type="image/png",
                    headers={"Cache-Control": "no-store"})


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: int, request: Request) -> dict:
    document = document_or_404(request, doc_id)
    with request.app.state.jobs.exclusive() as blocked:
        if blocked:
            raise ApiError(409, blocked)
        rejected = request.app.state.repo.delete_document(doc_id)
    forget_views(request)
    library.forget_files(document)
    return {"deleted": doc_id, "rejected_questions": rejected}
