"""Experiments: sweeps, resumable runs, pairwise verdicts, Pareto front, confirmation on test, active config."""

import json
from pathlib import Path

import pytest

from ragstudio.core import experiments, pipeline
from ragstudio.core.settings import InvalidSetting
from tests.test_library import wait
from tests.test_pipeline import config, library, ollama  # noqa: F401 (fixtures)

QUESTIONS = [
    ("train", "What is the first phase of wound healing?", "wound.txt", "Haemostasis is the first phase of wound healing."),
    ("train", "What do neutrophils do?", "wound.txt", "Neutrophils clean the wound during the first days."),
    ("train", "What do fibroblasts lay down?", "wound.txt", "Fibroblasts lay down collagen."),
    ("train", "Co dělají ledviny?", "ledviny.md", "Ledviny filtrují krev a tvoří moč."),
    ("train", "Co je glomerulus?", "ledviny.md", "Glomerulus je klubíčko kapilár."),
    ("test", "Co vstřebávají tubuly zpět do krve?", "ledviny.md", "Tubuly vstřebávají vodu a soli zpět do krve."),
    ("test", "What builds granulation tissue?", "wound.txt", "Proliferation builds granulation tissue."),
]


@pytest.fixture
def eval_set(client, repo, library):
    set_id = repo.create_eval_set("wounds and kidneys", None, {}, [])
    for split, question, filename, quote in QUESTIONS:
        added = client.post(f"/api/evals/{set_id}/questions", json={
            "kind": "factual", "question": question, "evidence": [{"doc_id": library[filename], "quote": quote}]})
        assert added.status_code == 200, added.json()
        client.put(f"/api/evals/questions/{added.json()['question']['id']}/split", json={"split": split})
    return set_id


def base(**stages):
    return pipeline.normalize(config(**stages))


def run_with(run_id: int, values: dict, quality=None, context=100.0) -> dict:
    """A finished train run with per-question recall `values` {question_id: value}."""
    mean = sum(values.values()) / len(values)
    return {"id": run_id, "split": "train", "status": "done", "config": base(), "changes": {},
            "summary": {"n": len(values), "metrics": {"recall": quality or {"mean": mean, "low": mean, "high": mean},
                                                      "context": {"mean": context}}},
            "results": [{"question_id": q, "recall": v} for q, v in values.items()]}


class TestExpand:
    def test_grid_duplicates_and_skips(self):
        grid = {"retrieval.method": ["bm25", "hybrid"], "retrieval.alpha": [0.3, 0.7], "retrieval.fusion": ["weighted"]}
        found = experiments.expand(base(), grid)
        # BM25 ignores alpha: its two combinations are one run. Hybrid+weighted uses it: two runs.
        assert len(found["runs"]) == 3 and found["duplicates"] == 1
        assert all(r["split"] == "train" and pipeline.normalize(r["config"]) == r["config"] for r in found["runs"])

        skipped = experiments.expand(base(), {"chunking.size": [60], "chunking.overlap": [0, 60]})
        assert len(skipped["runs"]) == 1
        assert skipped["skipped"][0]["changes"] == {"chunking.size": 60, "chunking.overlap": 60}
        assert skipped["skipped"][0]["code"].startswith("config.")

    def test_effective_ignores_what_the_method_does_not_read(self):
        bm25 = base(retrieval={"method": "bm25"})
        other = base(retrieval={"method": "bm25", "alpha": 0.9, "rrf_k": 5}, embedding={"model": "other"},
                     generation={"model": "claude-haiku-5-5", "backend": "cli"})
        assert experiments.effective(bm25) == experiments.effective(other)
        assert experiments.effective(bm25) != experiments.effective(base(retrieval={"method": "bm25", "stem": 4}))
        rrf = base(retrieval={"method": "hybrid", "fusion": "rrf", "alpha": 0.2})
        assert experiments.effective(rrf) == experiments.effective(base(retrieval={"method": "hybrid", "alpha": 0.8}))
        assert experiments.effective(rrf) != experiments.effective(base(retrieval={"method": "hybrid", "rrf_k": 10}))

    @pytest.mark.parametrize("grid, code", [
        ({"generation.backend": ["a"]}, "unknown_parameter"),
        ({"retrieval.top_k": []}, "bad_values"),
        ({"retrieval.top_k": [3, 3]}, "repeated_value"),
        ({"retrieval.top_k": list(range(1, 13)), "chunking.size": list(range(100, 1300, 100)),
          "retrieval.stem": [0, 4]}, "too_many_runs"),
    ])
    def test_bad_grids(self, grid, code):
        with pytest.raises(experiments.ExperimentError) as error:
            experiments.expand(base(), grid)
        assert error.value.code == code


class TestStatistics:
    def test_pareto(self):
        points = [(1, 100, 0.9), (2, 50, 0.8), (3, 120, 0.85), (4, 50, 0.7), (5, 200, 0.9)]
        assert experiments.pareto(points) == {1, 2}

    def test_leader_and_pairwise_verdicts(self):
        questions = range(1, 21)
        leader = run_with(1, {q: 1.0 for q in questions})
        worse = run_with(2, {q: 0.5 for q in questions})                      # lower on every question
        close = run_with(3, {q: (0.0 if q == 7 else 1.0) for q in questions})  # one question apart
        analysis = experiments.analyze([leader, worse, close], "recall", "context")
        assert analysis["leader"] == 1
        verdicts = {i: row["verdict"] for i, row in analysis["rows"].items()}
        assert verdicts == {1: "best", 2: "worse", 3: "same"} and analysis["same"] == 1
        assert analysis["rows"][2]["difference"]["low"] > 0

    def test_confirming_skips_runs_without_the_metric(self):
        # The leader is the base, so the runner-up challenges it; a run with no value is never picked.
        leader = run_with(1, {1: 1.0, 2: 1.0})
        unmeasured = run_with(2, {1: 0.0, 2: 0.0}, quality={"mean": None, "low": None, "high": None})
        runner_up = run_with(3, {1: 0.5, 2: 0.5})
        runner_up["config"] = base(retrieval={"top_k": 3})
        wanted = experiments.confirm_runs({"judge": None, "base": base()}, [leader, unmeasured, runner_up], "recall")
        assert [w["config"]["retrieval"]["top_k"] for w in wanted] == [base()["retrieval"]["top_k"], 3]

    def test_confirmation_compares_with_the_challenger_of_its_metric(self):
        # Confirmed on recall (leader A, against the base), then on mrr (leader C): three runs are on
        # test, and the mrr confirmation must set C against the base, not against A.
        def run(run_id, split, top_k, recall, mrr):
            found = run_with(run_id, {1: recall, 2: recall})
            found["split"], found["config"] = split, base(retrieval={"top_k": top_k})
            found["summary"]["metrics"]["mrr"] = {"mean": mrr, "low": mrr, "high": mrr}
            for result in found["results"]:
                result["mrr"] = mrr
            return found

        default = base()["retrieval"]["top_k"]
        runs = [run(1, "train", default, 0.5, 0.5), run(2, "train", 3, 0.9, 0.4), run(3, "train", 4, 0.6, 0.9),
                run(4, "test", 3, 0.8, 0.4), run(5, "test", default, 0.5, 0.5), run(6, "test", 4, 0.6, 0.8)]
        experiment = {"judge": None, "base": base()}
        found = experiments.confirmation(experiment, runs, "mrr")
        assert (found["status"], found["winner"], found["challenger"]) == ("done", 6, 5)
        found = experiments.confirmation(experiment, runs, "recall")
        assert (found["winner"], found["challenger"]) == (4, 5)
        # On test only the leader so far: its challenger has not run.
        assert experiments.confirmation(experiment, runs[:3] + runs[5:], "recall")["status"] == "not_run"

    def test_pairing_finds_what_overlapping_intervals_hide(self):
        # Questions differ a lot in difficulty; B is better by 0.05 on each of them.
        a = run_with(1, {q: q / 25 for q in range(1, 21)})
        b = run_with(2, {q: q / 25 + 0.05 for q in range(1, 21)})
        assert experiments.paired(b, a, "recall")["low"] > 0

    def test_usd_axis_needs_a_priced_model(self):
        run = run_with(1, {1: 1.0})
        assert experiments.analyze([run], "recall", "usd")["cost_available"] is False
        run["config"]["generation"].update({"backend": "cli", "model": "claude-haiku-5-5"})
        analysis = experiments.analyze([run], "recall", "usd")
        assert analysis["cost_available"] and analysis["rows"][1]["cost"] > 0


class TestSweep:
    def test_sweep_runs_finds_a_leader_and_confirms_on_test(self, client, repo, eval_set, ollama, monkeypatch, tmp_path):
        body = {"eval_set_id": eval_set, "base": config(), "name": "first sweep",
                "grid": {"retrieval.method": ["bm25", "dense", "hybrid"], "retrieval.top_k": [1, 3]}}
        estimate = client.post("/api/experiments/estimate", json=body).json()
        assert estimate["runs"] == 6 and estimate["questions"] == 5 and estimate["cost_usd"] == 0
        assert estimate["chunk_sets"] == 1 and estimate["to_chunk"] == 2 and estimate["embed_tokens"] > 0

        started = client.post("/api/experiments", json=body).json()
        job = wait(client, started["job"]["id"])
        assert job["kind"] == "experiment" and [r["status"] for r in job["results"]] == ["done"] * 6
        found = client.get(f"/api/experiments/{started['id']}").json()
        assert [r["status"] for r in found["runs"]] == ["done"] * 6
        analysis = found["analysis"]
        assert analysis["leader"] is not None and analysis["rows"][str(analysis["leader"])]["verdict"] == "best"
        assert any(row["pareto"] for row in analysis["rows"].values())
        assert {c["parameter"] for c in found["curves"]} == {"retrieval.method", "retrieval.top_k"}
        assert all(p["quality"] is not None for c in found["curves"] for p in c["points"])
        assert found["confirmation"] == {"status": "not_run", "leader": analysis["leader"]}

        response = client.post(f"/api/experiments/{started['id']}/run")
        assert response.status_code == 409 and response.json()["code"] == "experiment.nothing_pending"

        # still running: refused before any test run is stored
        with monkeypatch.context() as patch:
            patch.setattr(experiments, "running", lambda jobs, experiment_id: True)
            response = client.post(f"/api/experiments/{started['id']}/confirm", json={"metric": "recall"})
        assert response.status_code == 409 and response.json()["code"] == "experiment.already_running"
        assert all(r["split"] == "train" for r in repo.experiment_runs(started["id"]))

        wait(client, client.post(f"/api/experiments/{started['id']}/confirm", json={"metric": "recall"}).json()["job"]["id"])
        found = client.get(f"/api/experiments/{started['id']}").json()
        confirmation = found["confirmation"]
        assert confirmation["status"] == "done" and confirmation["verdict"] in ("better", "same", "worse")
        test_runs = [r for r in found["runs"] if r["split"] == "test"]
        assert len(test_runs) == 2 and all(r["summary"]["n"] == 2 for r in test_runs)
        # confirming again adds nothing new
        assert client.post(f"/api/experiments/{started['id']}/confirm", json={}).status_code == 409

        a, b = found["runs"][0]["id"], found["runs"][1]["id"]
        compared = client.get(f"/api/experiments/{started['id']}/compare", params={"a": a, "b": b}).json()
        assert len(compared["rows"]) == 5 and compared["rows"][0]["question"]
        assert compared["difference"]["n"] == 5

        active = client.post(f"/api/experiments/runs/{analysis['leader']}/activate").json()["active"]
        assert active["label"].startswith("first sweep #")
        assert client.get("/api/settings").json()["pipeline.active"] == active

        # a run stored before a stage existed still becomes active, complete, and shows as the active one
        def drop_stage(connection):
            old = json.loads(connection.execute("SELECT config FROM experiment_runs WHERE id = ?", (a,)).fetchone()[0])
            old.pop("routing")
            connection.execute("UPDATE experiment_runs SET config = ? WHERE id = ?", (json.dumps(old), a))
        repo.writer.write(drop_stage)
        active = client.post(f"/api/experiments/runs/{a}/activate").json()["active"]
        assert "routing" in active["config"]
        shown = next(r for r in client.get(f"/api/experiments/{started['id']}").json()["runs"] if r["id"] == a)
        assert shown["config"] == active["config"]

        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        (tmp_path / "Downloads").mkdir()
        path = client.post(f"/api/experiments/{started['id']}/export").json()["path"]
        exported = json.loads(Path(path).read_text(encoding="utf-8"))
        assert Path(path).parent == tmp_path / "Downloads" and len(exported["runs"]) == 8
        assert exported["runs"][0]["results"][0]["question_id"]

        assert client.delete(f"/api/experiments/{started['id']}").json() == {"deleted": started["id"]}
        assert client.get("/api/experiments").json()["experiments"] == []

    def test_an_interrupted_sweep_resumes_and_failed_runs_are_retried(self, client, repo, eval_set, ollama):
        grid = {"retrieval.method": ["bm25", "dense"]}
        runs = experiments.expand(base(), grid)["runs"]
        experiment_id = repo.create_experiment("closed mid-sweep", eval_set, base(), grid, runs)
        ollama.running = False
        job = wait(client, client.post(f"/api/experiments/{experiment_id}/run").json()["job"]["id"])
        statuses = {r["item"].split(" ", 1)[1]: r["status"] for r in job["results"]}
        assert statuses == {"method=bm25": "done", "method=dense": "failed"}
        failed = next(r for r in repo.experiment_runs(experiment_id) if r["status"] == "failed")
        assert failed["error_code"].startswith("embed.")

        ollama.running = True
        job = wait(client, client.post(f"/api/experiments/{experiment_id}/run").json()["job"]["id"])
        assert [r["status"] for r in job["results"]] == ["done"]
        assert [r["status"] for r in repo.experiment_runs(experiment_id)] == ["done", "done"]

    def test_requests_refused(self, client, repo, eval_set, ollama):
        body = {"eval_set_id": eval_set, "grid": {"retrieval.top_k": [2, 4]}}
        assert client.post("/api/experiments", json={**body, "eval_set_id": 999}).status_code == 404
        response = client.post("/api/experiments", json={**body, "grid": {"generation.backend": ["x"]}})
        assert response.status_code == 422 and response.json()["code"] == "experiment.unknown_parameter"
        assert client.get("/api/experiments/999").status_code == 404
        response = client.post("/api/experiments/estimate", json={**body, "base": {"retrieval": {"top_k": 0}}})
        assert response.status_code == 422 and response.json()["code"] == "config.invalid_value"


class TestActiveConfig:
    def test_only_a_complete_configuration_can_be_active(self, repo):
        repo.set_setting("pipeline.active", {"config": base(), "label": "mine"})
        with pytest.raises(InvalidSetting):
            repo.set_setting("pipeline.active", {"config": {"retrieval": {"top_k": 3}}, "label": "partial"})
        with pytest.raises(InvalidSetting):
            repo.set_setting("pipeline.active", {"config": base(), "label": ""})
        repo.set_setting("pipeline.active", None)
