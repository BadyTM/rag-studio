"""Starts RAG Studio: database, API server, then the window.

    python -m ragstudio              the desktop window
    python -m ragstudio --browser    the same UI in your default browser (handy for devtools)

The server runs on a thread in this process, bound to 127.0.0.1 on a free port
chosen by the OS. The window gets the per-launch token in the URL fragment,
which never reaches the server or its logs.
"""

import argparse
import os
import secrets
import shutil
import socket
import sys
import threading
import time
import webbrowser

from . import config
from .app import create_app
from .core.jobs import Jobs
from .db import migrate
from .db.repo import Repo
from .db.writer import Writer


def _start_server(app, port: int) -> tuple[object, threading.Thread, int]:
    import uvicorn

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", port))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, name="api-server", daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("the API server did not start")
        time.sleep(0.02)
    return server, thread, port


def _attach_log() -> None:
    """Under pythonw sys.stdout and sys.stderr are None, and uvicorn's logging
    setup calls sys.stdout.isatty(). Point both at a log file, fresh each launch."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    log = open(config.log_path(), "w", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = log
    if sys.stderr is None:
        sys.stderr = log


def main(argv: list[str] | None = None) -> int:
    _attach_log()
    parser = argparse.ArgumentParser(prog="ragstudio")
    parser.add_argument("--browser", action="store_true", help="open in the default browser instead of a window")
    parser.add_argument("--port", type=int, default=0, help="fixed port (default: any free one)")
    args = parser.parse_args(argv)

    # Uploads left over from a run that ended mid-import; their job died with it.
    shutil.rmtree(config.incoming_dir(), ignore_errors=True)

    writer = Writer(config.db_path()).start()
    jobs = Jobs()
    try:
        writer.write(migrate.apply)
        repo = Repo(config.db_path(), writer)
        token = secrets.token_urlsafe(24)
        server, thread, port = _start_server(create_app(repo, token, jobs), args.port)
        url = f"http://127.0.0.1:{port}/#t={token}"
        try:
            if args.browser:
                print(f"RAG Studio is running at {url}\nPress Ctrl+C to stop.", flush=True)
                webbrowser.open(url)
                while thread.is_alive():
                    thread.join(0.5)
            else:
                from . import window
                window.run(url, repo, debug=bool(os.environ.get("RAGSTUDIO_DEBUG")))
        except KeyboardInterrupt:
            pass
        finally:
            server.should_exit = True
            thread.join(5)
    finally:
        jobs.shutdown()
        writer.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
