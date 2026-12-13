"""Eval sets: evidence validation, question generation, splits, the tuning corpus, retrieval metrics."""

import json
import random

import pytest

from ragstudio.core import evals
from ragstudio.core.evals import generate, score
from ragstudio.core.evals.validate import locate, matchable
from ragstudio.core.llm import Reply
from tests.test_library import wait
from tests.test_pipeline import KIDNEY, WOUND, build, config, library, ollama  # noqa: F401 (fixtures)


def find(raw: str, quote: str):
    found = locate(matchable(raw), quote)
    return found if isinstance(found, str) else raw[found[0]:found[1]]


class TestValidate:
    """Fixtures for every matching rule: what a faithful copy may differ in, and what it may not."""

    RAW = ("Hojení ran probíhá ve čtyřech fázích.\nPrvní je hemo-\nstáza: destičky vytvoří  \"zátku\" "
           "během minut.\fStrana 2\nFibroblasty tvo￾\nří kolagen – základ granulační tkáně. Efﬁcient ﬁbrin.")

    @pytest.mark.parametrize("quote, expected", [
        ("Hojení ran probíhá ve čtyřech fázích.", "Hojení ran probíhá ve čtyřech fázích."),
        # line breaks and runs of spaces are one space; the span still ends where the raw text does
        ("fázích. První je", "fázích.\nPrvní je"),
        ("destičky vytvoří „zátku“ během minut.", "destičky vytvoří  \"zátku\" během minut."),
        # a word hyphenated across a line, by the layout or by pdfium's marker
        ("První je hemostáza", "První je hemo-\nstáza"),
        ("Fibroblasty tvoří kolagen", "Fibroblasty tvo￾\nří kolagen"),
        # dashes, ligatures, case, composed vs decomposed diacritics
        ("kolagen - základ granulační tkáně", "kolagen – základ granulační tkáně"),
        ("efficient fibrin.", "Efﬁcient ﬁbrin."),
        ("HOJENÍ RAN PROBÍHÁ", "Hojení ran probíhá"),
        ("Hojení ran probíhá", "Hojení ran probíhá"),
        # across a page break
        ("během minut. Strana 2 Fibroblasty", "během minut.\fStrana 2\nFibroblasty"),
    ])
    def test_faithful_copies_are_found(self, quote, expected):
        assert find(self.RAW, quote) == expected

    @pytest.mark.parametrize("quote, code", [
        ("Hojení ran probíhá ve ... fázích.", "quote_not_found"),      # skipped words
        ("Hojení ran probíhá v pěti fázích.", "quote_not_found"),      # a changed word
        ("Hojeni ran probiha ve ctyrech fazich.", "quote_not_found"),  # diacritics dropped are a change
        ("Wound healing has four phases.", "quote_not_found"),         # a translation
        ("První je", "quote_too_short"),
        ("x" * 1300, "quote_too_long"),
    ])
    def test_edits_are_not(self, quote, code):
        assert find(self.RAW, quote) == code

    def test_symbol_font_quotes_as_the_cleaned_text_shows_them(self):
        raw = "Přechodová funkce : Q    Q"
        assert find(raw, "funkce δ: Q × Σ → Q") == raw[raw.index("funkce"):]
        assert find(raw, "funkce : Q    Q") == raw[raw.index("funkce"):]


class TestSplits:
    def test_split_of_is_stable_and_near_the_share(self):
        sides = [evals.split_of(1, f"question {n}") for n in range(1000)]
        assert sides == [evals.split_of(1, f"question {n}") for n in range(1000)]
        assert 0.25 < sides.count("test") / 1000 < 0.35

    def test_resplit_is_stratified_by_kind(self):
        questions = ([{"id": n, "kind": "factual", "status": "validated"} for n in range(10)]
                     + [{"id": 100 + n, "kind": "multi_hop", "status": "validated"} for n in range(5)]
                     + [{"id": 200, "kind": "factual", "status": "rejected"}])
        splits = evals.resplit(questions, 0.4, seed=3)
        assert 200 not in splits
        assert sum(1 for n in range(10) if splits[n] == "test") == 4
        assert sum(1 for n in range(5) if splits[100 + n] == "test") == 2


class TestMetrics:
    def chunk(self, doc, start, end, tokens=10):
        return {"doc_id": doc, "raw_start": start, "raw_end": end, "body": "x" * (end - start),
                "tokens_per_char": tokens / (end - start), "tokens": tokens}

    def test_one_question_by_hand(self):
        evidence = [{"doc_id": 1, "raw_start": 100, "raw_end": 150}]
        miss, hit = self.chunk(2, 0, 100), self.chunk(1, 80, 130)
        corpus = [miss, hit, self.chunk(1, 130, 200), self.chunk(1, 300, 400)]
        found = score.metrics(evidence, [miss, hit], [miss, hit], corpus)
        assert found["doc_hit"] == 1.0 and found["hit"] == 1.0
        assert found["recall"] == pytest.approx(30 / 50)
        assert found["mrr"] == 0.5
        # ideal: both relevant corpus chunks at ranks 1 and 2; got one at rank 2
        assert found["ndcg"] == pytest.approx((1 / 1.584962500721156) / (1 + 1 / 1.584962500721156))
        assert found["precision"] == pytest.approx(30 / 150)
        assert found["context"] == 20 and found["wasted"] == 10

    def test_nothing_relevant(self):
        evidence = [{"doc_id": 1, "raw_start": 0, "raw_end": 10}]
        other = self.chunk(2, 0, 100)
        found = score.metrics(evidence, [other], [other], [other])
        assert (found["hit"], found["recall"], found["mrr"], found["ndcg"], found["doc_hit"]) == (0, 0, 0, 0, 0)

    def test_bootstrap_interval(self):
        values = [1.0] * 30 + [0.0] * 10
        found = score.interval(values)
        assert found["mean"] == 0.75 and found["low"] < 0.75 < found["high"]
        wider = score.interval(values[::4])
        assert wider["high"] - wider["low"] > found["high"] - found["low"]
        assert score.interval([]) == {"mean": None, "low": None, "high": None}


def reply(payload) -> Reply:
    text = payload if isinstance(payload, str) else "```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```"
    return Reply(text=text, backend="cli", model="claude-haiku-5-5")


GOOD = "Platelets form a clot within minutes."
CZECH = "Glomerulus je klubíčko kapilár."


class FakeGenerator:
    """Answers each kind of task with one valid and one invented question."""

    def __init__(self):
        self.calls = []

    def __call__(self, repo, generation, system, messages, purpose):
        self.calls.append({"generation": generation, "system": system, "user": messages[0]["content"],
                           "purpose": purpose})
        user = messages[0]["content"]
        n = len(self.calls)
        # A quote from whichever document each letter is
        a, b = (GOOD, CZECH) if "[A] wound" in user else (CZECH, GOOD)
        if "two-turn" in user:
            item = {"previous": {"question": "What is haemostasis?", "answer": "The first phase."},
                    "question": f"How fast does it happen? {n}", "answer": "Minutes.",
                    "evidence": [{"source": "A", "quote": a}]}
        elif "both sources" in user:
            item = {"question": f"Compare clotting and filtration {n}", "answer": "...",
                    "evidence": [{"source": "A", "quote": a}, {"source": "[B]", "quote": b}]}
        elif "does not answer" in user:
            item = {"question": f"What colour is a scab? {n}", "answer": "", "evidence": []}
        else:
            item = {"question": f"What forms a clot? {n}", "answer": "Platelets.",
                    "evidence": [{"source": "A", "quote": a}]}
        invented = {"question": f"Invented {n}", "answer": "x",
                    "evidence": [{"source": "A", "quote": "This sentence is in no document at all."}]}
        if "both sources" in user:      # real quotes, but only from one source: rejected with spans placed
            invented["evidence"] = [{"source": "A", "quote": a}]
        return reply({"questions": [item, invented]})


@pytest.fixture
def generator(monkeypatch):
    fake = FakeGenerator()
    monkeypatch.setattr(generate, "complete", fake)
    return fake


def generate_set(client, library, counts, **extra):
    body = {"doc_ids": sorted(library.values()), "counts": counts, "per_section": 2,
            "generator": {"backend": "cli", "model": "claude-haiku-5-5"}, **extra}
    response = client.post("/api/evals/generate", json=body)
    assert response.status_code == 200, response.json()
    started = response.json()
    return started["set_id"], wait(client, started["job"]["id"])


class TestGenerate:
    def test_sections_and_plan(self, repo, library):
        tasks = generate.plan(repo, sorted(library.values()), {"factual": 5, "multi_hop": 2}, per_section=2)
        assert [(t["kind"], t["n"]) for t in tasks] == [("factual", 2), ("factual", 2), ("factual", 1), ("multi_hop", 2)]
        hop = tasks[-1]["sections"]
        assert len(hop) == 2 and hop[0]["doc_id"] != hop[1]["doc_id"]

    def test_multi_hop_partner_shares_vocabulary(self):
        pool = [{"doc_id": 1, "text": "platelets clot the wound quickly"},
                {"doc_id": 1, "text": "platelets and fibrin seal the wound"},      # the neighbour: skipped
                {"doc_id": 2, "text": "glomerulus filters blood in kidneys"},
                {"doc_id": 3, "text": "a wound heals when platelets form a clot"}]
        assert generate._partner(pool, pool[0], random.Random(0)) is pool[3]
        assert generate._partner(pool[:1], pool[0], random.Random(0)) is None

    def test_prompt_language_and_letters(self, repo, library):
        [task] = generate.plan(repo, [library["wound.txt"]], {"follow_up": 1}, per_section=1)
        system, user = generate.prompts(task, "cs")
        assert "in Czech" in system and '"previous"' in system
        assert user.startswith("Write 1 two-turn") and "[A] wound" in user

    def test_generation_validates_and_keeps_rejects(self, client, repo, library, generator):
        set_id, job = generate_set(client, library, {"factual": 2, "multi_hop": 2, "unanswerable": 2, "follow_up": 2})
        assert job["status"] == "done" and all(r["status"] == "done" for r in job["results"])
        assert {c["purpose"] for c in generator.calls} == {"eval_generate"}
        questions = client.get(f"/api/evals/{set_id}").json()["questions"]
        validated = [q for q in questions if q["status"] == "validated"]
        rejected = [q for q in questions if q["status"] == "rejected"]
        assert {q["kind"] for q in validated} == {"factual", "multi_hop", "unanswerable", "follow_up"}
        codes = {q["kind"]: q["reject_code"] for q in rejected}
        assert codes == {"factual": "quote_not_found", "multi_hop": "multi_hop_one_source",
                         "follow_up": "follow_up_needs_previous"}     # an unanswerable one needs no quote
        assert all(e["raw_start"] is None for q in rejected if q["kind"] == "factual" for e in q["evidence"])
        hop = next(q for q in validated if q["kind"] == "multi_hop")
        assert {e["filename"] for e in hop["evidence"]} == {"wound.txt", "ledviny.md"}
        for q in validated:
            for e in q["evidence"]:
                raw = repo.document_text(e["doc_id"])
                assert raw[e["raw_start"]:e["raw_end"]] in (GOOD, CZECH) and e["page"] == 1
        follow = next(q for q in validated if q["kind"] == "follow_up")
        assert follow["previous"]["question"] == "What is haemostasis?"
        listed = client.get("/api/evals").json()["sets"][0]
        assert listed["train"] + listed["test"] == len(validated) and listed["rejected"] == len(rejected)

    def test_bad_json_is_sent_back_once_then_fails_the_task_only(self, client, library, monkeypatch):
        calls = []

        def unreadable(repo, generation, system, messages, purpose):
            calls.append(messages)
            return reply("Sure! Here are some questions.")

        monkeypatch.setattr(generate, "complete", unreadable)
        _, job = generate_set(client, library, {"factual": 1})
        assert [(r["status"], r["code"]) for r in job["results"]] == [("failed", "generator_bad_json")]
        assert len(calls) == 2
        assert [m["role"] for m in calls[1]] == ["user", "assistant", "user"]
        assert "could not be read as JSON" in calls[1][-1]["content"]

    def test_a_retry_that_reads_is_used(self, client, library, monkeypatch):
        replies = iter([reply("{oops"), reply({"questions": [{"question": "What forms a clot?", "answer": "x",
                                                               "evidence": [{"source": "A", "quote": GOOD}]}]})])
        monkeypatch.setattr(generate, "complete", lambda *a, **k: next(replies))
        set_id, job = generate_set(client, library, {"factual": 1}, doc_ids=[library["wound.txt"]])
        assert job["results"][0]["validated"] == 1

    def test_raw_line_breaks_inside_strings_are_read(self):
        text = '{"questions": [{"question": "q", "evidence": [{"source": "A", "quote": "first line\nsecond line"}]}]}'
        assert generate.parse(text)[0]["evidence"][0]["quote"] == "first line\nsecond line"

    def test_claude_api_needs_confirmation(self, client, library, generator):
        body = {"doc_ids": sorted(library.values()), "counts": {"factual": 4}, "per_section": 2,
                "generator": {"backend": "api", "model": "claude-haiku-5-5"}}
        response = client.post("/api/evals/generate", json=body)
        assert response.status_code == 409 and response.json()["code"] == "confirm_required"
        estimate = response.json()["params"]["estimate"]
        assert estimate["calls"] == 2 and estimate["paid"] and estimate["cost_max_usd"] > estimate["cost_usd"] > 0
        assert client.get("/api/evals").json()["sets"] == [] and generator.calls == []
        response = client.post("/api/evals/generate", json={**body, "confirmed": True})
        assert response.status_code == 200
        assert wait(client, response.json()["job"]["id"])["status"] == "done" and len(generator.calls) == 2

    def test_estimate_is_free(self, client, library, generator):
        body = {"doc_ids": [library["wound.txt"]], "counts": {"factual": 3}, "per_section": 3,
                "generator": {"backend": "ollama", "model": "qwen3:8b"}}
        estimate = client.post("/api/evals/estimate", json=body).json()
        assert estimate["calls"] == 1 and estimate["cost_usd"] == 0 and not estimate["paid"]
        assert generator.calls == []


class TestEditing:
    @pytest.fixture
    def empty_set(self, repo, library):
        return repo.create_eval_set("hand made", None, {}, [])

    def test_add_edit_delete(self, client, library, empty_set):
        body = {"kind": "factual", "question": "What forms a clot?", "answer": "Platelets",
                "evidence": [{"doc_id": library["wound.txt"], "quote": "platelets form a clot"}]}
        added = client.post(f"/api/evals/{empty_set}/questions", json=body).json()["question"]
        assert added["status"] == "validated" and added["model"] is None and added["evidence"][0]["page"] == 1

        bad = {**body, "evidence": [body["evidence"][0], {"doc_id": library["wound.txt"], "quote": "Leukocytes clot."}]}
        response = client.put(f"/api/evals/questions/{added['id']}", json=bad)
        assert response.status_code == 422
        assert response.json() == {"code": "quote_not_found", "params": {"index": 1}}

        edited = client.put(f"/api/evals/questions/{added['id']}", json={**body, "split": "test"}).json()["question"]
        assert edited["status"] == "edited" and edited["split"] == "test"
        shown = client.get(f"/api/evals/questions/{added['id']}/evidence").json()["evidence"][0]
        assert shown["text"] == "Platelets form a clot" and shown["after"].startswith(" within minutes")

        moved = client.put(f"/api/evals/questions/{added['id']}/split", json={"split": "train"}).json()["question"]
        assert moved["split"] == "train" and moved["status"] == "edited"
        assert client.put(f"/api/evals/questions/{added['id']}/split", json={"split": "x"}).status_code == 422

        assert client.delete(f"/api/evals/questions/{added['id']}").status_code == 200
        assert client.get(f"/api/evals/{empty_set}").json()["questions"] == []

    def test_removing_a_document_rejects_the_questions_it_was_evidence_for(self, client, library, empty_set):
        # Scored against the evidence left, a multi-hop question would quietly become another question.
        wound = {"doc_id": library["wound.txt"], "quote": "platelets form a clot"}
        kidney = {"doc_id": library["ledviny.md"], "quote": "Ledviny filtrují krev a tvoří moč."}
        post = lambda body: client.post(f"/api/evals/{empty_set}/questions", json=body).json()["question"]["id"]
        both = post({"kind": "multi_hop", "question": "Clots and kidneys?", "evidence": [wound, kidney]})
        kidneys = post({"kind": "factual", "question": "Co dělají ledviny?", "evidence": [kidney]})

        assert client.get(f"/api/documents/{library['wound.txt']}").json()["citing_questions"] == 1
        removed = client.delete(f"/api/documents/{library['wound.txt']}").json()
        assert removed["rejected_questions"] == 1
        questions = {q["id"]: q for q in client.get(f"/api/evals/{empty_set}").json()["questions"]}
        assert (questions[both]["status"], questions[both]["reject_code"]) == ("rejected", "document_deleted")
        assert questions[kidneys]["status"] == "validated"
        assert [q["id"] for q in score.scorable(list(questions.values()), None)] == [kidneys]

    def test_kind_rules(self, client, library, empty_set):
        post = lambda body: client.post(f"/api/evals/{empty_set}/questions", json=body).json()
        assert post({"kind": "factual", "question": "x?"})["code"] == "evidence_missing"
        assert post({"kind": "follow_up", "question": "And then?",
                     "evidence": [{"doc_id": library["wound.txt"], "quote": GOOD}]})["code"] == "follow_up_needs_previous"
        unanswerable = post({"kind": "unanswerable", "question": "What colour is a scab?",
                             "evidence": [{"doc_id": library["wound.txt"], "quote": GOOD}]})["question"]
        assert unanswerable["evidence"] == []

    def test_corpus_sources_and_distractors(self, client, repo, library, empty_set):
        wound, kidney = library["wound.txt"], library["ledviny.md"]
        client.post(f"/api/evals/{empty_set}/questions", json={
            "kind": "factual", "question": "q?", "evidence": [{"doc_id": wound, "quote": GOOD}]})
        corpus = client.put(f"/api/evals/{empty_set}/corpus", json={"distractors": [kidney, wound, 999]}).json()["corpus"]
        assert corpus == sorted([{"doc_id": wound, "role": "source"}, {"doc_id": kidney, "role": "distractor"}],
                                key=lambda c: c["doc_id"])
        corpus = client.put(f"/api/evals/{empty_set}/corpus", json={"distractors": []}).json()["corpus"]
        assert corpus == [{"doc_id": wound, "role": "source"}]


class TestScore:
    def test_scores_a_configuration_with_intervals(self, client, library, generator, ollama):
        set_id, _ = generate_set(client, library, {"factual": 4, "multi_hop": 2, "unanswerable": 2})
        cfg = config(retrieval={"method": "bm25", "top_k": 2})
        response = client.post(f"/api/evals/{set_id}/score", json={"config": cfg})
        assert response.status_code == 409 and response.json()["code"] == "index_not_built"

        build(client, cfg)
        job = wait(client, client.post(f"/api/evals/{set_id}/score", json={"config": cfg}).json()["job"]["id"])
        summary = job["summary"]
        questions = client.get(f"/api/evals/{set_id}").json()["questions"]
        scorable = [q for q in questions if q["status"] == "validated" and q["kind"] != "unanswerable"]
        assert summary["n"] == len(scorable) == len(job["results"]) and summary["k"] == 2
        assert summary["corpus"] == 2 and set(summary["by_kind"]) == {"factual", "multi_hop"}
        for name in score.METRICS:
            m = summary["metrics"][name]
            assert m["low"] <= m["mean"] <= m["high"]
        assert summary["metrics"]["doc_hit"]["mean"] > 0
        assert ollama.calls("/api/embed") == []          # BM25 scoring never embeds

        # The last score is kept with the set, for after a restart, and goes with it.
        kept = client.get(f"/api/evals/{set_id}").json()["last_score"]
        assert kept["summary"] == summary and kept["results"] == job["results"]
        assert kept["split"] == "all" and kept["config"]["retrieval"]["top_k"] == 2 and kept["created_at"]
        client.delete(f"/api/evals/{set_id}")
        assert client.app.state.repo.last_score(set_id) is None

    def test_delete_set_waits_for_running_jobs(self, client, repo, monkeypatch):
        set_id = repo.create_eval_set("busy", None, {}, [])
        monkeypatch.setattr(client.app.state.jobs, "busy", lambda: True)
        response = client.delete(f"/api/evals/{set_id}")
        assert response.status_code == 409 and response.json()["code"] == "job_running"
        assert client.get(f"/api/evals/{set_id}").status_code == 200

    def test_split_filter_and_nothing_to_score(self, client, repo, library):
        set_id = repo.create_eval_set("empty", None, {}, [])
        response = client.post(f"/api/evals/{set_id}/score", json={"config": config(), "split": "test"})
        assert response.status_code == 409 and response.json()["code"] == "nothing_to_score"
