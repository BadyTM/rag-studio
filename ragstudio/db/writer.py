"""The one thread that writes to SQLite.

SQLite allows a single writer at a time. Several threads each writing on their
own connection get `database is locked` as soon as two of them overlap, which is
what StudyApp learned the hard way. So every write is a function handed to this
thread, which runs them one after another on its own connection, each in its
own transaction. Readers open their own connections and, thanks to WAL, never
wait for it.
"""

import queue
import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any

from .connection import connect

WriteFn = Callable[[sqlite3.Connection], Any]
_STOP = object()


class Writer:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="db-writer", daemon=True)

    def start(self) -> "Writer":
        self._thread.start()
        return self

    def submit(self, fn: WriteFn) -> Future:
        """Queues a write. The future carries its return value or its exception."""
        if not self._thread.is_alive():
            raise RuntimeError("the writer thread is not running")
        future: Future = Future()
        self._queue.put((fn, future))
        return future

    def write(self, fn: WriteFn, timeout: float = 30) -> Any:
        """Runs a write and waits for it.

        A write still queued after `timeout` (behind a long VACUUM, say) is cancelled and
        raises TimeoutError: it will never happen. One the writer has already begun is waited
        for, so the caller never reports as failed a write that then lands anyway.
        """
        future = self.submit(fn)
        try:
            return future.result(timeout)
        except FutureTimeout:
            if future.cancel():
                raise TimeoutError("the database writer is busy; nothing was written") from None
            return future.result()

    def stop(self, timeout: float = 5) -> None:
        """Finishes the queued writes, then closes the connection."""
        if self._thread.is_alive():
            self._queue.put(_STOP)
            self._thread.join(timeout)

    def _run(self) -> None:
        connection = connect(self.path)
        try:
            while True:
                item = self._queue.get()
                if item is _STOP:
                    break
                fn, future = item
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    with connection:            # commit on success, roll back on error
                        result = fn(connection)
                except BaseException as error:  # noqa: BLE001 -- handed to the caller
                    future.set_exception(error)
                else:
                    future.set_result(result)
        finally:
            connection.close()
