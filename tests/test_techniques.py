"""Query-time techniques: multi-query, HyDE, LLM rerank, parent expansion."""

import numpy as np

from ragstudio.core import experiments, techniques
from ragstudio.core.evals import judge
from ragstudio.core.retrieve.search import rank
from tests.fake_ollama import vector
from tests.test_pipeline import build, config, library, ollama  # noqa: F401  (fixtures)

KIDNEYS = "How do the kidneys work?"     # shares no word with the Czech notes on kidneys


def run(client, cfg, question):
    return client.post("/api/playground/run", json={"config": cfg, "question": question})


def chat_purposes(repo):
    return [u["purpose"] for u in repo.usage() if u["backend"] == "ollama" and u["purpose"] != "embed"]


class TestFusion:
    def test_more_queries_are_fused(self):
        texts = ["wound healing haemostasis", "ledviny filtrují krev", "unrelated words here"]
        vectors = np.array([vector(t) for t in texts], dtype=np.float32)
        params = {"method": "dense", "top_k": 2, "min_score": 0.0, "mmr": False}
        alone = rank("wound", np.array(vector("wound healing")), vectors, None, params)
        assert [r["index"] for r in alone if r["used"]][0] == 0
        fused = rank("wound", np.array(vector("wound healing")), vectors, None, params,
                     more=[("ledviny", np.array(vector("ledviny krev")))])
        assert {r["index"] for r in fused if r["used"]} == {0, 1}
        # dense shows the best any query reached
        assert next(r for r in fused if r["index"] == 1)["dense"] > next(r for r in alone if r["index"] == 1)["dense"]


class TestMultiQuery:
    def test_other_wordings_find_what_the_question_misses(self, client, repo, library, ollama):
        cfg = config(retrieval={"top_k": 1})
        build(client, cfg)
        assert run(client, cfg, KIDNEYS).json()["retrieved"][0]["filename"] == "wound.txt"

        ollama.respond = lambda body: ('{"queries": ["Co dělají ledviny?", "How do the kidneys work?", "Ledviny a krev"]}'
                                       if "other search queries" in body["messages"][0]["content"]
                                       else "Ledviny filtrují krev [1].")
        multi = config(retrieval={"top_k": 1}, query={"transform": "multi", "variants": 3})
        result = run(client, multi, KIDNEYS).json()
        assert result["retrieved"][0]["filename"] == "ledviny.md"
        stage = next(s for s in result["stages"] if s["stage"] == "transform")
        assert stage["queries"] == ["Co dělají ledviny?", "Ledviny a krev"]       # the repeat of the question is dropped
        assert stage["reused"] is False
        transform_call = next(c for c in ollama.calls("/api/chat") if "other search queries" in c["messages"][0]["content"])
        assert transform_call["options"]["num_ctx"] == 8192 and transform_call["options"]["temperature"] == 0.0

        again = run(client, {**multi, "retrieval": {"top_k": 2}}, KIDNEYS).json()       # other retrieval settings
        assert next(s for s in again["stages"] if s["stage"] == "transform")["reused"] is True
        assert chat_purposes(repo).count("multi_query") == 1

    def test_hyde_searches_with_a_passage(self, client, repo, library, ollama):
        cfg = config(retrieval={"top_k": 1}, query={"transform": "hyde"})
        build(client, cfg)
        ollama.respond = lambda body: ("Ledviny filtrují krev a tvoří moč."
                                       if "short passage" in body["messages"][0]["content"] else "Ledviny [1].")
        result = run(client, cfg, KIDNEYS).json()
        assert result["retrieved"][0]["filename"] == "ledviny.md"
        assert "hyde" in chat_purposes(repo)


class TestRerank:
    def test_the_model_picks_from_more_candidates(self, client, repo, library, ollama):
        plain = config(retrieval={"top_k": 4})
        build(client, plain)
        question = "What is the first phase of wound healing?"
        order = [r["id"] for r in run(client, plain, question).json()["retrieved"] if r["used"]]

        ollama.respond = lambda body: ('{"order": [3, 1]}' if "rank passages" in body["messages"][0]["content"]
                                       else "Answer [1].")
        cfg = config(retrieval={"top_k": 1}, rerank={"method": "llm", "candidates": 4})
        result = run(client, cfg, question).json()
        used = [r for r in result["retrieved"] if r["used"]]
        assert [r["id"] for r in used] == [order[2]]           # the model's first choice, not retrieval's
        assert result["retrieved"][1]["id"] == order[0] and result["retrieved"][1]["reason"] == "reranked_out"
        stage = next(s for s in result["stages"] if s["stage"] == "rerank")
        assert stage["status"] == "done" and stage["candidates"] == 4 and stage["selected"] == 1
        prompt = next(c for c in ollama.calls("/api/chat") if "rank passages" in c["messages"][0]["content"])
        assert "[4]" in prompt["messages"][1]["content"] and prompt["options"]["num_ctx"] == techniques.RERANK_NUM_CTX

    def test_an_unreadable_reply_is_an_error(self, client, library, ollama):
        cfg = config(rerank={"method": "llm", "candidates": 3})
        build(client, cfg)
        ollama.reply = "I cannot say."
        response = run(client, cfg, "What is the first phase of wound healing?")
        assert response.status_code == 409 and response.json()["code"] == "rerank_unreadable"

    def test_passages_are_cut_to_fit_the_context_window(self):
        window = techniques.RERANK_NUM_CTX
        cfg = {"generation": {"num_ctx": 4096}}               # a rerank gets a larger window than the answer
        assert techniques.passage_chars(cfg, 50) * 50 / techniques.CHARS_PER_TOKEN <= window - 600 - 200
        assert techniques.passage_chars(cfg, 15) >= 2500       # whole 512-token chunks
        assert techniques.passage_chars({"generation": {"num_ctx": 131072}}, 5) == techniques.RERANK_PASSAGE_CHARS


class TestParentExpansion:
    def test_a_hit_brings_its_neighbours_as_one_source(self, client, library, ollama):
        cfg = config(retrieval={"top_k": 1}, context={"neighbors": 1})
        build(client, cfg)
        result = run(client, cfg, "Haemostasis platelets clot").json()
        user = result["prompt"]["user"]
        assert "Haemostasis is the first phase" in user and "Inflammation follows" in user
        assert "[2]" not in user                                # joined into one source
        assert "Ledviny" not in user                            # neighbours come from the same document only


class TestCosts:
    def test_an_estimate_never_calls_a_model(self, client, library, ollama):
        cfg = config(query={"transform": "multi"}, rerank={"method": "llm"})
        build(client, cfg)
        found = client.post("/api/playground/estimate", json={"config": cfg, "question": KIDNEYS}).json()
        assert found["extra_calls"] == 2 and ollama.calls("/api/chat") == []

    def test_plan_counts_transforms_once_and_reranks_per_run(self, repo):
        from ragstudio.core import pipeline
        questions = [{"id": 1, "kind": "factual"}, {"id": 2, "kind": "multi_hop"}]
        base = {"query": {"transform": "multi"}, "rerank": {"method": "llm"}}
        configs = [pipeline.normalize({**base, "retrieval": {"top_k": k}}) for k in (3, 6)]
        found = judge.plan(repo, configs, questions, None)
        assert found["helpers"] == 2 + 2 * 2 and found["paid"] is False

    def test_sweep_settings_matter_only_when_used(self):
        base = config()
        off = experiments.expand(base, {"query.variants": [2, 4], "rerank.candidates": [10, 20]})
        assert len(off["runs"]) == 1 and off["duplicates"] == 3
        on = experiments.expand({**base, "query": {"transform": "multi"}}, {"query.variants": [2, 4]})
        assert len(on["runs"]) == 2
        models = experiments.expand({**base, "rerank": {"method": "llm"}}, {"generation.model": ["qwen3:8b", "llama3:8b"]})
        assert len(models["runs"]) == 2                         # the rerank model is the answer model
