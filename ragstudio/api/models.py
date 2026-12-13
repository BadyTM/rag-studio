"""Which models exist: Ollama's installed ones, the Claude CLI, the Claude API models with a price."""

from fastapi import APIRouter, Request

from ..core import cleanup, keys, ollama_api, pricing
from ..core.llm import claude_cli

router = APIRouter()


@router.get("/models")
def models(request: Request, quick: bool = False) -> dict:
    """`quick` leaves out the API key status (a Credential Manager read, ~0.3 s) and the
    embedding cache size: what a model picker needs, fast enough to ask on every open."""
    version = ollama_api.version()
    installed = []
    if version:
        try:
            installed = ollama_api.models()
        except ollama_api.OllamaUnavailable:
            version = None
    return {
        "ollama": {"running": version is not None, "version": version, "url": ollama_api.base_url(),
                   "models": installed},
        "cli": {"found": claude_cli.find_claude() is not None},
        "api": None if quick else keys.status()["anthropic"],
        "claude_models": sorted(pricing.table()["models"]),
        "pricing_checked": pricing.table().get("checked"),
        "embedding_cache": None if quick else request.app.state.repo.embedding_cache_stats(),
    }


@router.post("/embeddings/clean")
def clean_cache(request: Request) -> dict:
    """Removes vectors nothing can ask for again, as a job (core/cleanup.py)."""
    repo, jobs = request.app.state.repo, request.app.state.jobs
    job = jobs.start("clean", ["cache"], run=lambda _: cleanup.clean(repo, jobs.quiet), label=lambda _: "cache")
    return {"job": jobs.get(job.id)}
