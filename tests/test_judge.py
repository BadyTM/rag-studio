"""The judge: answers graded by a judge, follow-ups rewritten before searching, judged experiments."""

import json

import pytest

from ragstudio.core import experiments, pipeline
from ragstudio.core.evals import judge, score
from tests.test_chat import is_condense
from tests.test_library import wait
from tests.test_pipeline import build, config, library, ollama  # noqa: F401 (fixtures)

JUDGE = {"backend": "ollama", "model": "qwen3:8b"}


def is_judge(body: dict) -> bool:
    return body["messages"][0]["content"].startswith("You grade an answer")


def verdict(claims=(True,), citations=(True,), correctness="correct", relevance="full") -> str:
    return json.dumps({"claims": [{"claim": f"claim {i}", "supported": s} for i, s in enumerate(claims)],
                       "citations": [{"id": f"C{i}", "supports": s} for i, s in enumerate(citations, 1)],
                       "correctness": correctness, "relevance": relevance, "note": ""})


class TestScores:
    def test_verdicts_count_up_to_metrics(self):
        checks = [{"id": "C1", "n": 1, "sentences": "a"}, {"id": "C2", "n": 2, "sentences": "b"}]
        found = judge.scores(json.loads(verdict((True, True, False, True), (True, False), "partial", "full")),
                             checks, unknown=1, has_reference=True)
        assert found == {"faithfulness": 0.75, "correctness": 0.5, "relevance": 1.0, "citations": 1 / 3}
        # without a reference answer there is nothing to be correct against
        assert judge.scores(json.loads(verdict(correctness="none")), checks[:1], 0, False)["correctness"] is None

    @pytest.mark.parametrize("broken", [
        {"claims": "yes", "citations": [], "relevance": "full"},                                   # not a list
        {"claims": [{"supported": "maybe"}], "citations": [], "correctness": "correct", "relevance": "full"},
        {"claims": [], "citations": [], "correctness": "fine", "relevance": "full"},               # unknown grade
        {"claims": [], "citations": [], "correctness": "correct", "relevance": "full"},            # C1 ungraded
    ])
    def test_a_verdict_not_shaped_as_asked_is_refused(self, broken):
        with pytest.raises(ValueError):
            judge.scores(broken, [{"id": "C1", "n": 1, "sentences": "a"}], 0, True)

    def test_the_app_lists_the_citations(self):
        sources = [{"n": 1}, {"n": 2}]
        checks, unknown = judge.citation_checks("Clots form first [1]. Then cells clean up [2][7].", sources)
        assert [(c["id"], c["n"]) for c in checks] == [("C1", 1), ("C2", 2)] and unknown == 1
        assert "Then cells clean up" in checks[1]["sentences"] and "[" not in checks[1]["sentences"]


QUESTIONS = [
    # kind, question, quote, reference answer, previous turn
    ("factual", "What is the first phase of wound healing?", "Haemostasis is the first phase of wound healing.",
     "Haemostasis.", None),
    ("follow_up", "And what comes after it?", "Inflammation follows.", "Inflammation.",
     {"question": "What is the first phase of wound healing?", "answer": "Haemostasis."}),
    ("unanswerable", "How long does a scar take to fade?", None, "", None),
]


@pytest.fixture
def judged_set(client, repo, library):
    set_id = repo.create_eval_set("judged", None, {}, [])
    for kind, question, quote, reference, previous in QUESTIONS:
        body = {"kind": kind, "question": question, "answer": reference, "previous": previous, "split": "train",
                "evidence": [{"doc_id": library["wound.txt"], "quote": quote}] if quote else []}
        response = client.post(f"/api/evals/{set_id}/questions", json=body)
        assert response.status_code == 200, response.json()
    return set_id


def answering(ollama, refuse_unanswerable=True):
    """The fake model: rewrites follow-ups, answers (NOT_FOUND for the scar question), judges."""
    def respond(body):
        if is_condense(body):
            return "And what comes after haemostasis in wound healing?"
        if is_judge(body):
            return "Here you go:\n```json\n" + verdict((True, False)) + "\n```"
        if "scar" in body["messages"][-1]["content"] and refuse_unanswerable:
            return "NOT_FOUND"
        return "Haemostasis comes first [1]."
    ollama.respond = respond


class TestJudgedScoring:
    def test_answers_are_judged_follow_ups_rewritten_refusals_counted(self, client, repo, judged_set, ollama):
        cfg = config()
        build(client, cfg)
        answering(ollama)
        estimate = client.post(f"/api/evals/{judged_set}/score/estimate", json={"config": cfg, "judge": JUDGE}).json()
        assert estimate["questions"] == 3 and estimate["answers"] == 3 and estimate["judgments"] == 2
        assert estimate["rewrites"] == 1 and not estimate["paid"] and estimate["cost_usd"] == 0

        job = client.post(f"/api/evals/{judged_set}/score", json={"config": cfg, "judge": JUDGE}).json()["job"]
        done = wait(client, job["id"])
        metrics = done["summary"]["metrics"]
        assert done["summary"]["judge"] == JUDGE
        assert metrics["faithfulness"]["mean"] == 0.5 and metrics["faithfulness"]["n"] == 2
        assert metrics["refusal"] == {**metrics["refusal"], "mean": 1.0, "n": 1}
        assert metrics["recall"]["n"] == 2          # the unanswerable question has no retrieval metrics

        rows = {r["kind"]: r for r in done["results"]}
        assert rows["follow_up"]["asked"] == "And what comes after haemostasis in wound healing?"
        searched = [b["input"][0] for b in ollama.calls("/api/embed") if "haemostasis in wound" in b["input"][0]]
        assert searched, "the follow-up was searched as rewritten"
        assert rows["factual"]["verdict"]["claims"][1]["supported"] is False
        assert rows["unanswerable"]["refusal"] == 1.0 and rows["unanswerable"]["verdict"] is None
        judged = [b for b in ollama.calls("/api/chat") if is_judge(b)]
        assert len(judged) == 2 and "Reference answer: Haemostasis." in judged[0]["messages"][1]["content"]
        assert judged[0]["options"]["num_ctx"] == judge.OLLAMA_NUM_CTX      # num_ctx is always sent to Ollama

        # scoring again asks for no rewrite: it is cached per rewriting model
        condensed = sum(1 for b in ollama.calls("/api/chat") if is_condense(b))
        wait(client, client.post(f"/api/evals/{judged_set}/score", json={"config": cfg}).json()["job"]["id"])
        assert sum(1 for b in ollama.calls("/api/chat") if is_condense(b)) == condensed

    def test_without_history_turns_a_follow_up_is_searched_as_asked(self, client, judged_set, ollama):
        # As in Ask mode: with no turns kept, nothing is rewritten, nor counted in the estimate.
        cfg = config(conversation={"history_turns": 0})
        build(client, cfg)
        answering(ollama)
        estimate = client.post(f"/api/evals/{judged_set}/score/estimate", json={"config": cfg}).json()
        assert estimate["rewrites"] == 0
        done = wait(client, client.post(f"/api/evals/{judged_set}/score", json={"config": cfg}).json()["job"]["id"])
        assert next(r for r in done["results"] if r["kind"] == "follow_up")["asked"] is None
        assert not any(is_condense(b) for b in ollama.calls("/api/chat"))

    def test_an_answered_unanswerable_question_and_an_unreadable_verdict(self, client, judged_set, ollama):
        cfg = config()
        build(client, cfg)
        answering(ollama, refuse_unanswerable=False)
        replies = iter(["not json at all", verdict()] * 3)
        fallback = ollama.respond
        ollama.respond = lambda body: next(replies) if is_judge(body) else fallback(body)
        done = wait(client, client.post(f"/api/evals/{judged_set}/score", json={"config": cfg, "judge": JUDGE})
                    .json()["job"]["id"])
        rows = {r["kind"]: r for r in done["results"]}
        assert rows["unanswerable"]["refusal"] == 0.0
        assert rows["factual"]["faithfulness"] == 1.0       # the second, readable verdict counted
        retried = next(b for b in ollama.calls("/api/chat") if is_judge(b) and len(b["messages"]) > 2)
        assert "could not be read as JSON" in retried["messages"][-1]["content"]

    def test_a_paid_judge_needs_confirmation(self, client, judged_set, ollama, monkeypatch):
        cfg = config()
        build(client, cfg)
        response = client.post(f"/api/evals/{judged_set}/score",
                               json={"config": cfg, "judge": {"backend": "api", "model": "claude-haiku-5-5"}})
        assert response.status_code == 409 and response.json()["code"] == "confirm_required"
        estimate = response.json()["params"]["estimate"]
        assert estimate["paid"] and estimate["judgments"] == 2 and 0 < estimate["cost_usd"] < 0.01
        bad = client.post(f"/api/evals/{judged_set}/score", json={"config": cfg, "judge": {"backend": "x"}})
        assert bad.status_code == 422


class TestJudgedExperiment:
    def test_generation_settings_are_runs_only_when_judged(self):
        base = experiments.pipeline.normalize(config())
        grid = {"generation.strict": [True, False]}
        assert len(experiments.expand(base, grid)["runs"]) == 1
        assert len(experiments.expand(base, grid, judged=True)["runs"]) == 2

    def test_sweep_judges_compares_on_judged_metrics_and_keeps_the_judge(self, client, repo, judged_set, ollama):
        answering(ollama)
        strict = ollama.respond

        def respond(body):
            # the lenient prompt "adds" outside knowledge; the judge finds it unsupported in the answer
            if "Prefer the sources" in body["messages"][0]["content"]:
                return "Haemostasis comes first, as everyone knows [1]."
            if is_judge(body) and "as everyone knows" in body["messages"][1]["content"]:
                return verdict((False,))
            return strict(body)
        ollama.respond = respond
        body = {"eval_set_id": judged_set, "base": config(), "grid": {"generation.strict": [True, False]}, "judge": JUDGE}
        estimate = client.post("/api/experiments/estimate", json=body).json()
        assert estimate["runs"] == 2 and estimate["calls"]["answers"] == 6 and estimate["calls"]["judgments"] == 4
        started = client.post("/api/experiments", json=body).json()
        job = wait(client, started["job"]["id"])
        assert [r["status"] for r in job["results"]] == ["done", "done"], job["results"]

        found = client.get(f"/api/experiments/{started['id']}", params={"metric": "faithfulness"}).json()
        assert found["experiment"]["judge"] == JUDGE
        runs = {r["changes"]["generation.strict"]: r for r in found["runs"]}
        assert runs[True]["summary"]["metrics"]["faithfulness"]["mean"] == 0.5
        assert runs[False]["summary"]["metrics"]["faithfulness"]["mean"] == 0.0
        assert found["analysis"]["leader"] == runs[True]["id"]
        compared = client.get(f"/api/experiments/{started['id']}/compare",
                              params={"a": runs[True]["id"], "b": runs[False]["id"], "metric": "faithfulness"}).json()
        assert compared["difference"]["n"] == 2       # only the questions faithfulness applies to are paired
        assert compared["rows"][0]["a"]["answer"]

        # retrieval-only experiments have no judged metric to lead on
        plain = client.post("/api/experiments", json={**body, "judge": None, "grid": {"retrieval.top_k": [1, 2]}}).json()
        wait(client, plain["job"]["id"])
        none = client.get(f"/api/experiments/{plain['id']}", params={"metric": "faithfulness"}).json()
        assert none["analysis"]["leader"] is None and none["experiment"]["judge"] is None

    def test_paid_runs_need_confirmation_to_start_and_resume(self, client, judged_set, ollama, monkeypatch):
        answering(ollama)
        body = {"eval_set_id": judged_set, "base": config(), "grid": {"retrieval.top_k": [1, 2]},
                "judge": {"backend": "api", "model": "claude-haiku-5-5"}}
        refused = client.post("/api/experiments", json=body)
        assert refused.status_code == 409 and refused.json()["code"] == "confirm_required"
        assert refused.json()["params"]["estimate"]["cost_usd"] > 0

        real = judge.complete

        def no_api(repo, generation, *args, **kwargs):
            if generation.backend == "api":
                raise judge.LlmError("no_api_key")
            return real(repo, generation, *args, **kwargs)
        monkeypatch.setattr(judge, "complete", no_api)
        started = client.post("/api/experiments", json={**body, "confirmed": True}).json()
        job = wait(client, started["job"]["id"])
        assert [r["status"] for r in job["results"]] == ["failed", "failed"]
        again = client.post(f"/api/experiments/{started['id']}/run", json={})
        assert again.status_code == 409 and again.json()["code"] == "confirm_required"
        assert again.json()["params"]["estimate"]["judgments"] == 4
        resumed = client.post(f"/api/experiments/{started['id']}/run", json={"confirmed": True})
        assert resumed.status_code == 200
        wait(client, resumed.json()["job"]["id"])

    def test_old_runs_without_judged_metrics_still_analyze(self):
        run = {"id": 1, "split": "train", "status": "done", "config": experiments.pipeline.normalize(config()),
               "changes": {}, "summary": {"n": 1, "metrics": {"recall": {"mean": 1.0, "low": 1.0, "high": 1.0},
                                                              "context": {"mean": 10.0}}},
               "results": [{"question_id": 1, "recall": 1.0}]}
        assert experiments.analyze([run], "faithfulness", "context")["leader"] is None
        assert experiments.analyze([run], "recall", "context")["leader"] == 1
        assert score.summarize([{"status": "done", "kind": "factual", "recall": 1.0}])["metrics"]["refusal"]["mean"] is None


class TestFixedHelpers:
    """What a sweep's results depend on besides its configurations stays as it was when it was made."""

    def test_the_rewriter_is_fixed_when_the_experiment_is_made(self, client, repo, judged_set, ollama):
        ollama.models["gemma3:4b"] = {"digest": "sha-gemma", "capabilities": ["completion"],
                                      "info": {"gemma3.context_length": 32768}}
        repo.set_setting("models.condense", {"backend": "ollama", "model": "qwen3:8b"})
        answering(ollama)
        body = {"eval_set_id": judged_set, "base": config(), "grid": {"retrieval.top_k": [1, 2]}}
        started = client.post("/api/experiments", json=body).json()
        wait(client, started["job"]["id"])
        experiment = repo.experiment(started["id"])
        assert experiment["condense"] == {"slot": {"backend": "ollama", "model": "qwen3:8b"}}

        repo.set_setting("models.condense", {"backend": "ollama", "model": "gemma3:4b"})
        repo.add_experiment_runs(started["id"], [{"config": pipeline.normalize(config(retrieval={"top_k": 3})),
                                                  "changes": {"retrieval.top_k": 3}, "split": "train"}])
        wait(client, client.post(f"/api/experiments/{started['id']}/run", json={}).json()["job"]["id"])
        rewriters = {b["model"] for b in ollama.calls("/api/chat") if is_condense(b)}
        assert rewriters == {"qwen3:8b"}              # rewritten once, then reused: never by the new slot
        assert [r["status"] for r in repo.experiment_runs(started["id"])] == ["done"] * 3

    def test_an_experiment_made_before_keeps_reading_the_live_slot(self, repo):
        repo.set_setting("models.condense", {"backend": "ollama", "model": "qwen3:8b"})
        assert experiments.rewriter_settings(repo, {"condense": None})["models.condense"]["model"] == "qwen3:8b"
        assert experiments.rewriter_settings(repo, {"condense": {"slot": None}})["models.condense"] is None

    def test_runs_routed_with_different_summaries_are_flagged(self, client, repo, judged_set, library, ollama):
        repo.store_summary(library["wound.txt"], "qwen3:8b", "Wound healing phases.")
        repo.store_summary(library["ledviny.md"], "qwen3:8b", "Ledviny a moč.")
        answering(ollama)
        body = {"eval_set_id": judged_set, "base": config(routing={"top_n": 1}), "grid": {"retrieval.top_k": [1, 2]}}
        started = client.post("/api/experiments", json=body).json()
        wait(client, started["job"]["id"])
        runs = repo.experiment_runs(started["id"], with_results=True)
        assert len({r["summary"]["summaries"] for r in runs}) == 1
        assert experiments.analyze(runs, "recall", "context")["mixed_summaries"] is False

        repo.store_summary(library["wound.txt"], "qwen3:8b", "How wounds heal, phase by phase.")
        repo.add_experiment_runs(started["id"], [{"config": pipeline.normalize(config(routing={"top_n": 1},
                                                                                      retrieval={"top_k": 3})),
                                                  "changes": {"retrieval.top_k": 3}, "split": "train"}])
        wait(client, client.post(f"/api/experiments/{started['id']}/run", json={}).json()["job"]["id"])
        found = client.get(f"/api/experiments/{started['id']}").json()
        assert found["analysis"]["mixed_summaries"] is True
