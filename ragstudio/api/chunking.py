"""The Chunking Lab: chunk a document live, and measure its tokens."""

from fastapi import APIRouter, Request

from ..core import chunking, lab, pipeline, tokens
from ..core.embed import EmbedError
from ..core.llm import LlmError
from ..core.text import CLEANUP_DEFAULTS
from . import ApiError
from .library import derived_view, document_or_404

router = APIRouter()


@router.get("/documents/{doc_id}/chunks")
def chunks(doc_id: int, request: Request, headers: bool = True, dehyphenate: bool = True,
           whitespace: bool = True, strategy: str = "recursive", size: int = 512, overlap: int = 64,
           min_size: int = 64, unit: str = "tokens", prepend_title: bool = False,
           prepend_heading: bool = False, breakpoint: int = 90, embedding: str | None = None) -> dict:
    """Chunks of the cleaned text with these options; positions index /text with the same options.
    Semantic chunking embeds the sentences with `embedding` (else the embedding slot, else the default)."""
    document = document_or_404(request, doc_id)
    derived = derived_view(request, doc_id, "clean", headers, dehyphenate, whitespace)
    params = chunking.Params(strategy, size, overlap, min_size, unit, prepend_title, prepend_heading, breakpoint)
    repo = request.app.state.repo
    model = embedding or repo.setting("models.embedding") or pipeline.defaults()["embedding"]["model"]
    try:
        return lab.chunk_document(repo, document, derived, params, model)
    except chunking.ChunkingError as error:
        raise ApiError(422, error.code, **error.params)
    except EmbedError as error:
        raise ApiError(409, f"embed.{error.code}", **error.params)


@router.post("/documents/{doc_id}/calibrate")
def calibrate(doc_id: int, request: Request) -> dict:
    """Measures chars/token with Claude's free token counter. Sends the document's text to Anthropic."""
    document = document_or_404(request, doc_id)
    derived = derived_view(request, doc_id, "clean", **CLEANUP_DEFAULTS)
    try:
        return tokens.calibrate(request.app.state.repo, document, derived.text)
    except LlmError as error:
        raise ApiError(502, f"llm.{error.code}", **error.params)
