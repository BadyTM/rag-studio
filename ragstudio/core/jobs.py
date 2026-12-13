"""Background jobs: long work that must not block a request or the window.

One worker thread runs jobs one after another; each job processes a list of
items and reports progress after every one. The frontend polls `snapshot()`.

Job state lives in memory. What a job has *done* lives in the database, and
every job is written so that running it again skips finished work: an import
recognises files already imported, an index build skips documents already
chunked and texts already embedded (core/index.py). A restart mid-job loses
only the progress bar.

A job can be asked to stop. It stops between items, and long items check
`stop_requested()` between model calls (raising `Stopped`), so stopping waits
for one call at most; anything kept so far stays kept. Such an item may also
`report()` how far it is, for the status bar.
"""

import itertools
import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from .. import config

log = logging.getLogger(__name__)

KEEP_FINISHED = 20

# The job the current worker thread is running, for stop_requested() and report().
_current = threading.local()


class Stopped(Exception):
    """Raised inside an item when its job was asked to stop."""


def stop_requested() -> bool:
    job = getattr(_current, "job", None)
    return bool(job and job.stopping)


def check_stop() -> None:
    if stop_requested():
        raise Stopped()


def report(code: str, **params) -> None:
    """How far the current item is: a code the frontend translates, with its numbers."""
    job = getattr(_current, "job", None)
    if job is not None:
        job.step = {"code": code, **params}


@dataclass
class Job:
    id: int
    kind: str
    total: int
    done: int = 0
    current: str | None = None
    status: str = "queued"          # queued, running, done, failed, stopped
    stopping: bool = False          # asked to stop; it stops after the current model call
    step: dict | None = None        # how far the current item is: {code, ...numbers}
    results: list[dict] = field(default_factory=list)
    summary: dict | None = None     # what `summarize` made of the results, once all are in
    started_at: str | None = None
    finished_at: str | None = None


class Jobs:
    def __init__(self):
        self._jobs: dict[int, Job] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job")
        # Questions answered outside the queue (Ask, Playground) read the library too.
        self._readers = 0
        self._use_lock = threading.Lock()

    def start(self, kind: str, items: list[Any], run: Callable[[Any], dict],
              label: Callable[[Any], str] = str, results: list[dict] | None = None,
              summarize: Callable[[list[dict]], dict] | None = None) -> Job:
        """Queues a job that calls `run(item)` for each item; each returns a result dict.

        `results` are outcomes already known before the job runs (files refused
        at upload), counted as done so the summary covers everything. `summarize(results)`
        runs after the last item; the job is done only once it has.
        """
        results = list(results or [])
        with self._lock:
            job = Job(next(self._ids), kind, len(items) + len(results), done=len(results), results=results)
            self._jobs[job.id] = job
            self._forget_old()
        self._pool.submit(self._run, job, items, run, label, summarize)
        return job

    def _run(self, job: Job, items: list[Any], run, label, summarize) -> None:
        job.status, job.started_at = "running", config.utc_now()
        _current.job = job
        try:
            for item in items:
                if job.stopping:
                    break
                job.current, job.step = label(item), None
                try:
                    result = run(item)
                except Stopped:
                    result = {"item": label(item), "status": "stopped"}
                except Exception:
                    log.exception("job %s item %r failed", job.id, item)
                    result = {"item": label(item), "status": "failed", "code": "unexpected"}
                if result.get("status") == "stopped":
                    break                  # not counted: it is still to do
                job.results.append(result)
                job.done += 1
            if job.stopping:
                job.status = "stopped"
            else:
                if summarize:
                    job.summary = summarize(job.results)
                job.status = "done"
        except Exception:
            log.exception("job %s failed", job.id)
            job.status = "failed"
        finally:
            _current.job = None
            job.current, job.step, job.finished_at = None, None, config.utc_now()

    def stop(self, job_id: int) -> bool:
        """Asks a queued or running job to stop. False when there is no such job still going."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in ("queued", "running"):
                return False
            job.stopping = True
            return True

    def begin_reading(self) -> None:
        """A question is being answered outside the queue; a delete waits for end_reading()."""
        with self._use_lock:
            self._readers += 1

    def end_reading(self) -> None:
        with self._use_lock:
            self._readers -= 1

    @contextmanager
    def reading(self) -> Iterator[None]:
        self.begin_reading()
        try:
            yield
        finally:
            self.end_reading()

    @contextmanager
    def exclusive(self) -> Iterator[str | None]:
        """For deleting a document: yields why it must not happen now ("job_running",
        "answer_running") or None. No question starts reading until the block ends."""
        with self._use_lock:
            yield "job_running" if self.busy() else "answer_running" if self._readers else None

    @contextmanager
    def quiet(self) -> Iterator[bool]:
        """For work that holds up the writer thread (VACUUM): yields whether no question is being
        answered outside the queue. No new one starts until the block ends; it waits, rather than
        having its writes time out behind the writer."""
        with self._use_lock:
            yield self._readers == 0

    def busy(self) -> bool:
        """Whether any job is queued or running. Deleting a document or an eval set waits for
        this to be False: a job reads its items lazily and would fail halfway with an unclear code."""
        with self._lock:
            return any(job.status in ("queued", "running") for job in self._jobs.values())

    def _forget_old(self) -> None:
        finished = [job for job in self._jobs.values() if job.status in ("done", "failed", "stopped")]
        for job in finished[:-KEEP_FINISHED]:
            del self._jobs[job.id]

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [asdict(job) for job in self._jobs.values()]

    def get(self, job_id: int) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return asdict(job) if job else None

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
