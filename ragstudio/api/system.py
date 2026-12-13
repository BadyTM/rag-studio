"""Health and settings."""

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel

from .. import __version__, config
from ..core import keys
from ..core.settings import InvalidSetting, UnknownSetting
from . import ApiError

router = APIRouter()


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "home": str(config.home())}


@router.get("/usage/totals")
def usage_totals(since: str, request: Request) -> dict:
    """What model calls cost since `since` (ISO 8601; the client sends its local midnight)."""
    try:
        moment = datetime.fromisoformat(since)
    except ValueError:
        raise ApiError(422, "bad_request")
    if moment.tzinfo is None:
        raise ApiError(422, "bad_request")
    stamp = moment.astimezone(timezone.utc).isoformat(timespec="seconds")
    return {"since": stamp, **request.app.state.repo.usage_totals(stamp)}


@router.get("/settings")
def get_settings(request: Request) -> dict:
    return request.app.state.repo.settings()


class SettingValue(BaseModel):
    value: Any


@router.put("/settings/{key}")
def put_setting(key: str, body: SettingValue, request: Request) -> dict:
    try:
        request.app.state.repo.set_setting(key, body.value)
    except UnknownSetting:
        raise ApiError(404, "unknown_setting", key=key)
    except InvalidSetting:
        raise ApiError(422, "invalid_setting", key=key)
    return {"key": key, "value": body.value}


# The Claude API key. Write-only: responses say whether one is stored, never what it is.

@router.get("/keys")
def key_status() -> dict:
    return keys.status()


class KeyValue(BaseModel):
    value: str


@router.put("/keys/anthropic")
def put_anthropic_key(body: KeyValue) -> dict:
    if not body.value.strip():
        raise ApiError(422, "empty_key")
    keys.set_anthropic_key(body.value)
    return keys.status()


@router.delete("/keys/anthropic")
def delete_anthropic_key() -> dict:
    keys.delete_anthropic_key()
    return keys.status()
