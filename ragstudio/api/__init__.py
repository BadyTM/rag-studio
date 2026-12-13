"""HTTP routes. Thin: they validate, call core/ or repo, and return data.

Errors leave as `{"code": ..., "params": {...}}` and never as display text;
the frontend owns every word the user reads.
"""

import hmac

from fastapi import Request


class ApiError(Exception):
    def __init__(self, status: int, code: str, **params):
        super().__init__(code)
        self.status = status
        self.code = code
        self.params = params


TOKEN_HEADER = "X-RagStudio-Token"


def require_token(request: Request) -> None:
    """Every /api call carries the per-launch token.

    The server listens on 127.0.0.1 only, but any web page open in a local
    browser can still send requests to localhost. The token, which only the
    app's own window knows, is what keeps those out.
    """
    sent = request.headers.get(TOKEN_HEADER, "")
    if not hmac.compare_digest(sent, request.app.state.token):
        raise ApiError(401, "unauthorized")
