"""Where things live.

Everything the app writes goes under one home folder, and that folder is never
the project. The project may sit in a synced folder such as OneDrive, and a sync
client copying a SQLite file in WAL mode is a reliable way to end up with a
broken one.
"""

import os
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
WEB_DIR = PACKAGE / "web"
ICON = WEB_DIR / "icon.ico"
MIGRATIONS_DIR = PACKAGE / "db" / "migrations"

APP_NAME = "RagStudio"
# Gives the taskbar button its own identity, so Windows does not file it under Python.
APP_ID = "RagStudio.App"


def home() -> Path:
    """The data folder: RAGSTUDIO_HOME, else %LOCALAPPDATA%\\RagStudio.

    Off Windows (CI) there is no LOCALAPPDATA, so it falls back to ~/.ragstudio.
    Created on first use.
    """
    override = os.environ.get("RAGSTUDIO_HOME")
    if override:
        path = Path(override)
    elif os.environ.get("LOCALAPPDATA"):
        path = Path(os.environ["LOCALAPPDATA"]) / APP_NAME
    else:
        path = Path.home() / ".ragstudio"
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return home() / "ragstudio.db"


def _subfolder(name: str) -> Path:
    path = home() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def files_dir() -> Path:
    """The library's own copies of imported files, named by their sha256."""
    return _subfolder("files")


def incoming_dir() -> Path:
    """Uploads waiting for the import job."""
    return _subfolder("incoming")


def log_path() -> Path:
    """Where output goes when there is no console (pythonw)."""
    return _subfolder("logs") / "ragstudio.log"


def page_cache_dir() -> Path:
    """Rendered PDF pages. Safe to delete; they are rendered again on demand."""
    return _subfolder("cache") / "pages"


def utc_now() -> str:
    """The one timestamp format: UTC, ISO 8601, seconds precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
