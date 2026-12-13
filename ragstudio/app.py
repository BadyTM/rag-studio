"""The FastAPI application: /api for data, everything else is the static web UI."""

import threading
from collections import OrderedDict

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .api import ApiError, chat, chunking, evals, experiments, library, models, playground, require_token, system
from .core.jobs import Jobs
from .db.repo import Repo


def create_app(repo: Repo, token: str, jobs: Jobs | None = None) -> FastAPI:
    app = FastAPI(title="RAG Studio", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.repo = repo
    app.state.token = token
    app.state.jobs = jobs or Jobs()
    app.state.view_cache = OrderedDict()
    app.state.view_cache_lock = threading.Lock()

    @app.exception_handler(ApiError)
    def api_error(request: Request, error: ApiError) -> JSONResponse:
        return JSONResponse({"code": error.code, "params": error.params}, status_code=error.status)

    @app.exception_handler(RequestValidationError)
    def bad_request(request: Request, error: RequestValidationError) -> JSONResponse:
        return JSONResponse({"code": "bad_request", "params": {}}, status_code=422)

    for router in (system.router, library.router, chunking.router, models.router, playground.router,
                   evals.router, experiments.router, chat.router):
        app.include_router(router, prefix="/api", dependencies=[Depends(require_token)])

    # Mounted last: it would otherwise answer for /api too.
    app.mount("/", NoCacheStatic(directory=config.WEB_DIR, html=True), name="web")
    return app


class NoCacheStatic(StaticFiles):
    """Static files that WebView2 is told not to cache.

    The files are local and tiny; a cached app.js after an update is a bug
    report waiting to happen, and there is nothing to gain from caching.
    """

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store"
        return response
