"""Stopping a long job, and keeping what it finished (sweeps, contextual index builds)."""

import threading

from ragstudio.core import experiments, jobs as jobs_module
from ragstudio.core.jobs import Jobs
from tests.test_experiments import base, eval_set  # noqa: F401  (fixtures)
from tests.test_library import wait
from tests.test_pipeline import build, config, library, ollama  # noqa: F401  (fixtures)

SITUATING = "situating one passage"


class TestJobs:
    def test_stops_between_items_and_counts_only_finished_ones(self):
        jobs, release, seen = Jobs(), threading.Event(), []

        def run(item):
            seen.append(item)
            if item == 1:
                release.wait(5)
            return {"item": str(item), "status": "done"}

        job = jobs.start("test", [1, 2, 3], run=run)
        while not seen:
            pass
        assert jobs.stop(job.id) is True
        release.set()
        while jobs.get(job.id)["status"] == "running":
            pass
        found = jobs.get(job.id)
        assert found["status"] == "stopped" and seen == [1] and found["done"] == 1
        assert jobs.stop(job.id) is False             # nothing to stop any more
        jobs.shutdown()

    def test_an_item_that_stops_inside_is_not_counted(self):
        jobs, ready = Jobs(), threading.Event()

        def run(item):
            ready.wait(5)                      # until `job` below exists
            jobs.stop(job.id)
            jobs_module.report("situating", done=1, total=9)
            jobs_module.check_stop()
            return {"item": str(item), "status": "done"}

        job = jobs.start("test", ["a", "b"], run=run)
        ready.set()
        while jobs.get(job.id)["status"] in ("queued", "running"):
            pass
        found = jobs.get(job.id)
        assert found["status"] == "stopped" and found["done"] == 0 and found["results"] == []
        assert found["step"] is None
        jobs.shutdown()

    def test_busy_while_a_job_is_queued_or_running(self):
        jobs, release = Jobs(), threading.Event()
        assert jobs.busy() is False
        job = jobs.start("test", [1], run=lambda item: release.wait(5) and {"item": "1", "status": "done"})
        assert jobs.busy() is True
        release.set()
        while jobs.get(job.id)["status"] in ("queued", "running"):
            pass
        assert jobs.busy() is False
        jobs.shutdown()

    def test_check_stop_outside_a_job_does_nothing(self):
        jobs_module.check_stop()
        assert jobs_module.stop_requested() is False


class TestContextualBuild:
    def test_stopping_keeps_the_notes_written_and_a_new_build_carries_on(self, client, repo, library, ollama):
        notes, stop_at = [], [2]

        def respond(body):
            if SITUATING not in body["messages"][0]["content"]:
                return "Answer [1]."
            notes.append(1)
            if len(notes) in stop_at:
                running = next(j for j in client.app.state.jobs.snapshot() if j["status"] == "running")
                client.app.state.jobs.stop(running["id"])
            return f"Note {len(notes)}."

        ollama.respond = respond
        cfg = config(contextual={"method": "llm"}, retrieval={"method": "bm25"})
        started = client.post("/api/index/build", json={"config": cfg}).json()["job"]
        job = wait(client, started["id"])
        assert job["status"] == "stopped" and len(notes) == 2
        assert client.post(f"/api/jobs/{started['id']}/stop").status_code == 409

        stop_at.clear()
        done = build(client, cfg)
        assert done["status"] == "done"
        status = client.post("/api/index/status", json={"config": cfg}).json()
        assert status["stale"] == 0
        # Every chunk was situated once in all: the two notes kept were not asked again.
        situated = [c for c in ollama.calls("/api/chat") if SITUATING in c["messages"][0]["content"]]
        assert len(situated) == status["chunks"] == len(notes)


class TestSweepOrder:
    def test_runs_without_a_call_per_chunk_go_first(self, repo, eval_set):
        grid = {"contextual.method": ["llm", "none"], "retrieval.top_k": [2, 3]}
        runs = experiments.expand(base(), grid)["runs"]
        experiment_id = repo.create_experiment("order", eval_set, base(), grid, runs)
        order = [r["config"]["contextual"]["method"] for r in experiments.pending(repo, experiment_id)]
        assert order == ["none", "none", "llm", "llm"]


class TestOllamaErrors:
    def generation(self):
        from ragstudio.core.llm import Generation
        return Generation(backend="ollama", model="qwen3:8b", max_tokens=50, num_ctx=8192, temperature=0.0)

    def test_a_server_error_is_tried_once_more(self, repo, ollama, monkeypatch):
        from ragstudio.core.llm import complete, ollama as ollama_llm
        monkeypatch.setattr(ollama_llm, "RETRY_SECONDS", 0)
        ollama.chat_errors = [(500, "CUDA error: out of memory")]
        reply = complete(repo, self.generation(), "s", [{"role": "user", "content": "q"}], purpose="test")
        assert reply.text and len(ollama.calls("/api/chat")) == 2

    def test_out_of_memory_twice_says_so(self, repo, ollama, monkeypatch):
        import pytest
        from ragstudio.core.llm import LlmError, complete, ollama as ollama_llm
        monkeypatch.setattr(ollama_llm, "RETRY_SECONDS", 0)
        ollama.chat_errors = [(500, "CUDA error: out of memory")] * 2
        with pytest.raises(LlmError) as error:
            complete(repo, self.generation(), "s", [{"role": "user", "content": "q"}], purpose="test")
        assert error.value.code == "out_of_memory"

    def test_a_request_error_is_not_retried(self, repo, ollama, monkeypatch):
        import pytest
        from ragstudio.core.llm import LlmError, complete, ollama as ollama_llm
        monkeypatch.setattr(ollama_llm, "RETRY_SECONDS", 0)
        ollama.chat_errors = [(400, "bad option")]
        with pytest.raises(LlmError) as error:
            complete(repo, self.generation(), "s", [{"role": "user", "content": "q"}], purpose="test")
        assert error.value.code == "ollama_error" and len(ollama.calls("/api/chat")) == 1
