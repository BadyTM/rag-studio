"""The pipeline: index building, the embedding cache, retrieval, context, answers, backends, the Playground API."""

import json
import subprocess
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from ragstudio.core import answer, context, ollama_api, pipeline, playground, pricing
from ragstudio.core.llm import Generation, LlmError, claude_api, claude_cli, complete
from ragstudio.core.retrieve.bm25 import Bm25, fold, tokenize
from ragstudio.core.retrieve.search import rank
from tests.fake_ollama import FakeOllama, vector
from tests.test_library import upload, wait


@pytest.fixture
def ollama(monkeypatch):
    fake = FakeOllama()
    transport = httpx.MockTransport(fake.handler)
    monkeypatch.setattr(ollama_api, "client", lambda: httpx.Client(transport=transport, base_url="http://ollama"))
    ollama_api.forget()
    playground._spaces.clear()
    return fake


WOUND = ("Wound healing\n\nHaemostasis is the first phase of wound healing. Platelets form a clot within minutes.\n\n"
         "Inflammation follows. Neutrophils clean the wound during the first days.\n\n"
         "Proliferation builds granulation tissue. Fibroblasts lay down collagen.")
KIDNEY = ("Ledviny\n\nLedviny filtrují krev a tvoří moč. Glomerulus je klubíčko kapilár.\n\n"
          "Tubuly vstřebávají vodu a soli zpět do krve.")


@pytest.fixture
def library(client):
    job = wait(client, upload(client, ("wound.txt", WOUND.encode(), "text/plain"),
                              ("ledviny.md", KIDNEY.encode(), "text/markdown"))["id"])
    return {r["item"]: r["id"] for r in job["results"]}


def config(**stages):
    base = {"chunking": {"strategy": "paragraph", "size": 60, "overlap": 0, "min_size": 0, "unit": "tokens"},
            "retrieval": {"top_k": 2}}
    for stage, values in stages.items():
        base[stage] = {**base.get(stage, {}), **values}
    return base


def build(client, cfg):
    job = client.post("/api/index/build", json={"config": cfg}).json()["job"]
    return wait(client, job["id"])


class TestConfig:
    def test_defaults_and_unknowns(self):
        normalized = pipeline.normalize({})
        assert normalized == pipeline.defaults()
        with pytest.raises(pipeline.ConfigError) as error:
            pipeline.normalize({"retrieval": {"top_kk": 3}})
        assert (error.value.code, error.value.params) == ("unknown_field", {"stage": "retrieval", "field": "top_kk"})
        with pytest.raises(pipeline.ConfigError):
            pipeline.normalize({"generation": {"backend": "openai"}})

    def test_chunk_set_key_ignores_query_stages(self):
        a = pipeline.normalize(config())
        b = pipeline.normalize(config(retrieval={"top_k": 9}, generation={"model": "x"}))
        assert pipeline.chunk_set_key(a) == pipeline.chunk_set_key(b)
        c = pipeline.normalize(config(chunking={"size": 61}))
        assert pipeline.chunk_set_key(a) != pipeline.chunk_set_key(c)


class TestIndex:
    def test_build_then_rebuild_embeds_nothing(self, client, repo, library, ollama):
        cfg = config()
        status = client.post("/api/index/status", json={"config": cfg}).json()
        assert status["stale"] == 2 and status["chunks"] == 0
        assert status["set_id"] is None and repo._one("SELECT COUNT(*) AS n FROM chunk_sets")["n"] == 0

        job = build(client, cfg)
        assert [r["status"] for r in job["results"]] == ["done", "done"]
        status = client.post("/api/index/status", json={"config": cfg}).json()
        assert status["stale"] == 0 and status["to_embed"] == 0 and status["chunks"] >= 5
        embedded = sum(len(b["input"]) for b in ollama.calls("/api/embed"))
        assert embedded == status["chunks"]

        build(client, cfg)
        assert sum(len(b["input"]) for b in ollama.calls("/api/embed")) == embedded, "a rebuild re-embedded"

    def test_identical_chunks_across_configs_are_embedded_once(self, client, library, ollama):
        build(client, config())
        before = sum(len(b["input"]) for b in ollama.calls("/api/embed"))
        # Another chunk set whose paragraphs come out the same: only min_size differs and folds nothing.
        build(client, config(chunking={"min_size": 1}))
        assert sum(len(b["input"]) for b in ollama.calls("/api/embed")) == before

    def test_new_digest_means_new_vectors(self, client, library, ollama):
        build(client, config())
        before = len(ollama.calls("/api/embed"))
        ollama.models["bge-m3:latest"]["digest"] = "sha-bge-2"
        ollama_api.forget()
        build(client, config())
        assert len(ollama.calls("/api/embed")) > before

    def test_chunks_keep_raw_spans(self, client, repo, library, ollama):
        build(client, config())
        set_id = client.post("/api/index/status", json={"config": config()}).json()["set_id"]
        for chunk in repo.chunks(set_id):
            raw = repo.document_text(chunk["doc_id"])
            assert raw[chunk["raw_start"]:chunk["raw_end"]] == chunk["body"]

    def test_ollama_down_is_reported_per_document(self, client, library, ollama):
        ollama.running = False
        job = build(client, config())
        assert {r["code"] for r in job["results"]} == {"embed.ollama_down"}

    def test_embed_always_sends_num_ctx_and_no_truncation(self, client, library, ollama):
        build(client, config())
        for body in ollama.calls("/api/embed"):
            assert body["options"]["num_ctx"] == 8192 and body["truncate"] is False


class TestRetrieval:
    def test_fold_and_prefix_stem(self):
        assert fold("Příliš žluťoučký kůň") == "Prilis zlutoucky kun"
        assert tokenize("Ledvinami a ledviny", folding=True, stem=5) == ["ledvi", "ledvi"]

    def test_bm25_prefers_matching_text(self):
        bm25 = Bm25(["ledviny filtrují krev", "srdce pumpuje krev", "plíce dýchají"], folding=True, stem=5)
        scores = bm25.scores("Co dělají ledvinami?", 1.2, 0.75)
        assert scores.argmax() == 0 and scores[2] == 0

    def test_hybrid_rrf_and_mmr(self):
        texts = ["kidney filters blood", "kidney filters blood daily", "heart pumps blood", "lungs breathe air"]
        vectors = np.array([vector(t) for t in texts], dtype=np.float32)
        params = pipeline.normalize({"retrieval": {"top_k": 2, "method": "hybrid"}})["retrieval"]
        ranked = rank("kidney filters", np.array(vector("kidney filters"), dtype=np.float32), vectors,
                      Bm25(texts, True, 0), params)
        assert [r["index"] for r in ranked if r["used"]] == [0, 1]
        # MMR with a low lambda trades the near-duplicate for something different.
        diverse = rank("kidney filters", np.array(vector("kidney filters"), dtype=np.float32), vectors,
                       Bm25(texts, True, 0), {**params, "mmr": True, "mmr_lambda": 0.3})
        assert [r["index"] for r in diverse if r["used"]][0] == 0
        assert 1 not in [r["index"] for r in diverse if r["used"]]

    def test_min_score_cuts_and_reports(self):
        texts = ["kidney filters blood", "lungs breathe air"]
        vectors = np.array([vector(t) for t in texts], dtype=np.float32)
        params = pipeline.normalize({"retrieval": {"top_k": 2, "method": "dense", "min_score": 0.5}})["retrieval"]
        ranked = rank("kidney", np.array(vector("kidney"), dtype=np.float32), vectors, None, params)
        assert [(r["index"], r["used"], r["reason"]) for r in ranked] == [(0, True, None), (1, False, "below_threshold")]

    def test_min_score_zero_keeps_a_negative_cosine(self):
        vectors = np.array([[1.0, 0.0], [-1.0, 0.1]], dtype=np.float32)
        params = pipeline.normalize({"retrieval": {"top_k": 2, "method": "dense", "min_score": 0.0}})["retrieval"]
        ranked = rank("q", np.array([1.0, 0.0], dtype=np.float32), vectors, None, params)
        assert [(r["index"], r["used"]) for r in ranked] == [(0, True), (1, True)] and ranked[1]["dense"] < 0


class TestContext:
    def chunk(self, id_, doc, start, end, body, score, page=1):
        return {"id": id_, "doc_id": doc, "filename": f"d{doc}.pdf", "page": page, "heading": None, "start": start,
                "end": end, "raw_start": start + 100, "raw_end": end + 100, "body": body, "score": score,
                "tokens_per_char": 0.25}

    def test_merges_overlapping_neighbours_and_numbers_sources(self):
        chunks = [self.chunk(1, 1, 0, 10, "abcdefghij", 0.9), self.chunk(2, 1, 6, 16, "ghijklmnop", 0.8),
                  self.chunk(3, 2, 0, 5, "other", 0.5)]
        sources, text = context.assemble(chunks, {"max_tokens": 1000, "order": "score", "merge_adjacent": True})
        assert [s["body"] for s in sources] == ["abcdefghijklmnop", "other"]
        assert sources[0]["raw_start"] == 100 and sources[0]["raw_end"] == 116
        assert text.startswith("[1] d1.pdf, page 1\nabcdefghijklmnop\n\n[2] d2.pdf, page 1\nother")

    def test_budget_and_edges_order(self):
        chunks = [self.chunk(i, i, 0, 400, "x" * 400, 1 - i / 10) for i in range(1, 6)]
        sources, _ = context.assemble(chunks, {"max_tokens": 350, "order": "edges", "merge_adjacent": True})
        assert len(sources) == 3                          # 115 tokens each
        assert [s["id"] for s in sources] == [1, 3, 2]    # best and second-best at the ends

    def test_document_order_keeps_files_of_the_same_name_apart(self):
        chunks = [self.chunk(1, 1, 0, 5, "one-a", 0.9), self.chunk(2, 2, 2, 7, "two-a", 0.8),
                  self.chunk(3, 1, 10, 15, "one-b", 0.7), self.chunk(4, 2, 0, 1, "t", 0.6)]
        for c in chunks:
            c["filename"] = "same.pdf"
        sources, _ = context.assemble(chunks, {"max_tokens": 1000, "order": "document", "merge_adjacent": False})
        assert [s["id"] for s in sources] == [1, 3, 4, 2]


class TestAnswer:
    def test_citations(self):
        assert answer.cited_numbers("A [2]. B [1, 3]. C [4-5][2].") == [2, 1, 3, 4, 5]
        assert answer.cited_numbers("Backwards [3-1].") == [1, 2, 3]

    def test_read_maps_numbers_to_sources_never_to_model_text(self):
        sources = [{"n": 1, "doc_id": 7, "filename": "a.pdf", "page": 3, "raw_start": 10, "raw_end": 50}]
        read = answer.read("It is so [1], see also [4].", sources)
        assert read["citations"] == [{"n": 1, "doc_id": 7, "filename": "a.pdf", "page": 3, "raw_start": 10, "raw_end": 50}]
        assert read["unknown"] == [4]
        assert answer.read("NOT_FOUND", sources)["not_found"] is True
        # a refusal explained first (qwen3 does this) is still a refusal; one that cites a source is an answer
        assert answer.read("The sources do not say how long it takes. NOT_FOUND", sources)["not_found"] is True
        assert answer.read("Part of it is here [1]; the rest is NOT_FOUND.", sources)["not_found"] is False

    def test_best_page_of_a_source_over_several_slides(self):
        text = "Moorův automat má výstupní funkci a počáteční stav [2]. Ledviny filtrují krev [1]."
        claim = answer.cited_text(text, 2)
        assert "Moorův" in claim and "Ledviny" not in claim and "[" not in claim
        slides = [(93, "Převodník má vstupní abecedu"), (94, "Mealyho automat"),
                  (95, "Mooreův automat: výstupní funkce, počáteční stav q0"), (96, "Příklad")]
        assert answer.best_page(answer.cited_text(text, 2), slides) == 95
        assert answer.best_page("nothing shared", slides) == 93


class TestPlayground:
    def test_run_with_ollama(self, client, repo, library, ollama):
        cfg = config()
        build(client, cfg)
        result = client.post("/api/playground/run", json={"config": cfg, "question": "What is the first phase of wound healing?"}).json()
        assert [s["stage"] for s in result["stages"]] == ["condense", "transform", "embed", "route", "retrieve", "rerank", "context", "answer"]
        assert result["retrieved"][0]["filename"] == "wound.txt" and result["retrieved"][0]["source"] == 1
        assert result["answer"]["citations"][0]["filename"] == "wound.txt"
        chat = ollama.calls("/api/chat")[0]
        assert chat["options"]["num_ctx"] == 8192 and chat["think"] is False
        assert "[1] wound.txt, page 1" in chat["messages"][1]["content"]
        usage = [(u["purpose"], u["backend"]) for u in repo.usage()]
        assert ("playground", "ollama") in usage

    def test_asking_again_embeds_nothing(self, client, library, ollama):
        cfg = config()
        build(client, cfg)
        body = {"config": cfg, "question": "Co dělají ledviny?"}
        client.post("/api/playground/run", json=body)
        embeds = len(ollama.calls("/api/embed"))
        second = client.post("/api/playground/run", json=body).json()
        assert len(ollama.calls("/api/embed")) == embeds
        assert next(s for s in second["stages"] if s["stage"] == "embed")["cached"] is True
        assert second["retrieved"][0]["filename"] == "ledviny.md"

    def test_an_empty_document_filter_is_refused_and_never_stands_for_the_whole_library(self, client, repo, library, ollama):
        cfg = config(retrieval={"method": "bm25"})
        build(client, cfg)
        body = {"config": cfg, "question": "wound healing"}
        refused = client.post("/api/playground/run", json={**body, "doc_ids": []})
        assert (refused.status_code, refused.json()["code"]) == (422, "no_documents")
        # Below the API: an empty filter has its own cache entry, in either order.
        cfg = pipeline.normalize(cfg)
        with pytest.raises(playground.PipelineError) as error:
            playground.space(repo, cfg, [])
        assert error.value.code == "no_chunks"
        assert len(playground.space(repo, cfg, None)["chunks"]) > 0
        with pytest.raises(playground.PipelineError):
            playground.space(repo, cfg, [])
        assert client.post("/api/playground/run", json={**body, "doc_ids": None}).status_code == 200

    def test_bm25_works_with_ollama_off(self, client, library, ollama):
        cfg = config(retrieval={"method": "bm25", "stem": 5})
        ollama.running = False
        job = build(client, cfg)           # BM25 needs no vectors: the build only chunks
        assert [r["status"] for r in job["results"]] == ["done", "done"]
        assert ollama.calls("/api/embed") == []
        ollama.running = True              # only for the answer; retrieval must not ask
        before = len(ollama.requests)
        result = client.post("/api/playground/run", json={"config": cfg, "question": "Co dělají ledvinami?"}).json()
        assert result["retrieved"][0]["filename"] == "ledviny.md"
        assert [path for path, _ in ollama.requests[before:] if path != "/api/chat" and path != "/api/tags"
                and path != "/api/show"] == []

    def test_vectors_embedded_later_are_picked_up(self, client, library, ollama):
        build(client, config(retrieval={"method": "bm25"}))      # chunks only, no vectors
        body = {"config": config(), "question": "Co dělají ledviny?"}
        response = client.post("/api/playground/run", json=body)
        assert response.status_code == 409 and response.json()["code"] == "index_not_embedded"
        build(client, config())
        result = client.post("/api/playground/run", json=body).json()
        assert result["error"] is None and result["retrieved"][0]["filename"] == "ledviny.md"

    def test_unbuilt_index_and_prompt_too_long(self, client, library, ollama):
        response = client.post("/api/playground/run", json={"config": config(), "question": "x"})
        assert response.status_code == 409 and response.json()["code"] == "index_not_built"
        cfg = config(generation={"num_ctx": 512, "max_tokens": 500})
        build(client, cfg)
        result = client.post("/api/playground/run", json={"config": cfg, "question": "wound healing"}).json()
        assert result["error"]["code"] == "llm.prompt_too_long"
        assert ollama.calls("/api/chat") == []

    def test_claude_api_needs_confirmation(self, client, repo, library, ollama, monkeypatch):
        cfg = config(generation={"backend": "api", "model": "claude-haiku-5-5", "max_tokens": 1000})
        build(client, cfg)
        monkeypatch.setattr(claude_api, "count_prompt", lambda repo, model, system, messages: 2000)
        response = client.post("/api/playground/run", json={"config": cfg, "question": "wound healing"})
        assert response.status_code == 409 and response.json()["code"] == "confirm_required"
        estimate = response.json()["params"]["estimate"]
        assert estimate["input_tokens"] == 2000 and estimate["paid"] is True
        assert estimate["cost_max_usd"] == pytest.approx((2000 * 0.10 + 1000 * 0.50) / 1e6)

        calls = []

        def fake_complete(repo, generation, system, messages, purpose, on_text=None):
            calls.append(generation)
            return claude_api.Reply(text="Haemostasis [1].", backend="api", model=generation.model, input_tokens=2000,
                                    output_tokens=10, cost_usd=0.000205)
        monkeypatch.setattr(claude_api, "complete", fake_complete)
        result = client.post("/api/playground/run", json={"config": cfg, "question": "wound healing", "confirmed": True}).json()
        assert result["answer"]["citations"] and calls[0].temperature is None


class TestBackends:
    def test_pricing_long_context_tier(self):
        assert pricing.cost("claude-opus-5-5", 1_000_000, 1_000_000) == pytest.approx(24.0)
        assert pricing.cost("claude-haiku-5-5", 200_000, 0) == pytest.approx(0.10)    # 0.50/M above 100k
        assert pricing.cost("qwen3:8b", 10**6, 10**6) == 0
        assert pricing.cost("claude-sonnet-5-5", 0, 0, cache_read=1_000_000) == pytest.approx(0.10)

    def test_claude_api_complete_logs_cost(self, repo, monkeypatch):
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        response = SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")], usage=usage, stop_reason="end_turn")
        sent = {}
        fake = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: sent.update(kw) or response))
        monkeypatch.setattr(claude_api, "_client", lambda: fake)
        reply = complete(repo, Generation("api", "claude-sonnet-5-5", max_tokens=500, effort="low"), "sys",
                         [{"role": "user", "content": "q"}], "test")
        assert reply.text == "ok" and reply.cost_usd == pytest.approx((1000 * 2 + 100 * 10) / 1e6)
        assert "temperature" not in sent and sent["output_config"] == {"effort": "low"}
        assert repo.usage()[-1]["cost_usd"] == pytest.approx(reply.cost_usd)

    def test_claude_api_refusal(self, repo, monkeypatch):
        usage = SimpleNamespace(input_tokens=10, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        response = SimpleNamespace(content=[], usage=usage, stop_reason="refusal")
        monkeypatch.setattr(claude_api, "_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: response)))
        with pytest.raises(LlmError) as error:
            complete(repo, Generation("api", "claude-opus-5-5"), "s", [{"role": "user", "content": "q"}], "test")
        assert error.value.code == "refused" and repo.usage()[-1]["error"] == "refused"

    def test_claude_api_budget_spent_on_thinking_is_an_error_not_an_empty_answer(self, repo, monkeypatch):
        usage = SimpleNamespace(input_tokens=10, output_tokens=200, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        thought = SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking="")], usage=usage,
                                  stop_reason="max_tokens")
        monkeypatch.setattr(claude_api, "_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: thought)))
        with pytest.raises(LlmError) as error:
            complete(repo, Generation("api", "claude-opus-5-5", max_tokens=200), "s", [{"role": "user", "content": "q"}], "test")
        assert (error.value.code, error.value.params) == ("thinking_budget", {"max_tokens": 200})
        logged = repo.usage()[-1]
        assert logged["error"] == "thinking_budget" and logged["cost_usd"] > 0      # the thinking was paid for

        cut = SimpleNamespace(content=[SimpleNamespace(type="text", text="A long answer")], usage=usage,
                              stop_reason="max_tokens")
        monkeypatch.setattr(claude_api, "_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: cut)))
        reply = complete(repo, Generation("api", "claude-opus-5-5", max_tokens=200), "s", [{"role": "user", "content": "q"}], "test")
        assert reply.text == "A long answer" and reply.warnings == ["max_tokens"]   # text, cut: a warning only

    def test_helper_calls_leave_room_to_think_on_the_api_only(self):
        from ragstudio.core import chat, summaries, techniques
        from ragstudio.core.evals import generate, judge
        from ragstudio.core.llm import THINKING_ROOM
        for backend in ("api", "cli", "ollama"):
            room = THINKING_ROOM if backend == "api" else 0
            cfg = pipeline.normalize({"generation": {"backend": backend, "model": "m"},
                                      "rerank": {"method": "llm"}, "query": {"transform": "hyde"}})
            slot = {"backend": backend, "model": "m"}
            condense = chat.condense_generation({"models.condense": slot}, cfg)
            assert (condense.max_tokens, condense.effort) == (chat.CONDENSE_MAX_TOKENS + room, "low")
            helper = techniques.generation(cfg, techniques.RERANK_MAX_TOKENS)
            assert (helper.max_tokens, helper.effort) == (techniques.RERANK_MAX_TOKENS + room, "low")
            assert [c[3] for c in techniques.calls(cfg)] == [techniques.TRANSFORM_MAX_TOKENS + room,
                                                              techniques.RERANK_MAX_TOKENS + room]
            assert summaries.generation(slot).max_tokens == summaries.MAX_TOKENS + room
            # Grading and writing questions keep the model's own effort, with the same room.
            assert (judge.generation(slot).max_tokens, judge.generation(slot).effort) == (judge.MAX_TOKENS + room, None)
            assert generate.generation(slot).max_tokens == generate.MAX_TOKENS + room

    def test_claude_cli(self, repo, monkeypatch):
        monkeypatch.setattr(claude_cli, "find_claude", lambda: "claude.cmd")
        seen = {}

        class FakeProcess:
            returncode = None

            def __init__(self, command, **kwargs):
                seen["command"] = command
                system_file = command[command.index("--system-prompt-file") + 1]
                seen["system"] = open(system_file, encoding="utf-8").read()

            def communicate(self, input=None, timeout=None):
                seen["input"], self.returncode = input, 0
                envelope = {"result": "Answer [1]", "is_error": False, "total_cost_usd": 0.0123,
                            "usage": {"input_tokens": 500, "output_tokens": 20}}
                return json.dumps(envelope), ""
        monkeypatch.setattr(subprocess, "Popen", FakeProcess)
        reply = complete(repo, Generation("cli", "claude-sonnet-5-5"), "Be brief.", [{"role": "user", "content": "q" * 10_000}], "test")
        assert reply.text == "Answer [1]" and reply.cost_usd == 0 and reply.api_equiv_usd == 0.0123
        assert seen["input"] == "q" * 10_000 and seen["system"].startswith("Be brief.")
        assert "--tools" in seen["command"] and "q" * 100 not in " ".join(seen["command"])
        logged = repo.usage()[-1]
        assert (logged["backend"], logged["cost_usd"], logged["api_equiv_usd"]) == ("cli", 0, 0.0123)

    @pytest.mark.parametrize("model", ['sonnet" & calc & "', "opus\nrm", "a b"])
    def test_claude_cli_refuses_a_model_name_cmd_would_read_as_commands(self, repo, monkeypatch, model):
        monkeypatch.setattr(claude_cli, "find_claude", lambda: "claude.cmd")
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran the CLI")))
        with pytest.raises(LlmError) as error:
            complete(repo, Generation("cli", model), "s", [{"role": "user", "content": "q"}], "test")
        assert error.value.code == "bad_model_name"

    def test_a_model_ollama_cannot_show_is_listed_without_details(self, client, ollama, monkeypatch):
        def failing_show(request):
            if request.url.path == "/api/show" and b"qwen3" in request.content:
                return httpx.Response(500, json={"error": "boom"})
            return ollama.handler(request)
        transport = httpx.MockTransport(failing_show)
        monkeypatch.setattr(ollama_api, "client", lambda: httpx.Client(transport=transport, base_url="http://ollama"))
        result = client.get("/api/models").json()
        assert {m["name"] for m in result["ollama"]["models"]} == {"bge-m3:latest", "qwen3:8b"}

    def test_models_endpoint(self, client, ollama):
        result = client.get("/api/models").json()
        assert result["ollama"]["running"] and result["ollama"]["version"] == "0.12.0"
        kinds = {m["name"]: m["kind"] for m in result["ollama"]["models"]}
        assert kinds == {"bge-m3:latest": "embedding", "qwen3:8b": "chat"}
        assert "claude-opus-5-5" in result["claude_models"]
        assert result["api"] is not None and result["embedding_cache"] is not None

    def test_quick_models_skip_key_and_cache(self, client, ollama, monkeypatch):
        from ragstudio.core import keys
        monkeypatch.setattr(keys, "status", lambda: (_ for _ in ()).throw(AssertionError("read the key store")))
        quick = client.get("/api/models", params={"quick": 1}).json()
        assert quick["api"] is None and quick["embedding_cache"] is None
        assert {m["name"] for m in quick["ollama"]["models"]} == {"bge-m3:latest", "qwen3:8b"}

    def test_one_ollama_client_is_kept(self, monkeypatch):
        monkeypatch.setattr(ollama_api, "_clients", {})
        assert ollama_api.client() is ollama_api.client()

    def test_models_endpoint_without_ollama(self, client, ollama):
        ollama.running = False
        assert client.get("/api/models").json()["ollama"] == {"running": False, "version": None,
                                                              "url": ollama_api.base_url(), "models": []}

    def test_defaults_use_model_slots(self, client):
        client.put("/api/settings/models.answer", json={"value": {"backend": "cli", "model": "claude-sonnet-5-5"}})
        client.put("/api/settings/models.embedding", json={"value": "qwen3-embedding:0.6b"})
        defaults = client.get("/api/pipeline/defaults").json()
        assert defaults["generation"]["backend"] == "cli" and defaults["embedding"]["model"] == "qwen3-embedding:0.6b"


class TestCaches:
    def test_the_installed_list_is_asked_for_once_per_few_seconds(self, repo, ollama):
        for _ in range(3):
            complete(repo, Generation("ollama", "qwen3:8b"), "s", [{"role": "user", "content": "q"}], "test")
        assert len(ollama.calls("/api/tags")) == 1
        assert len(ollama_api.models()) == 2 and len(ollama.calls("/api/tags")) == 2     # a listing is always fresh

    def test_a_model_removed_within_those_seconds_is_still_not_installed(self, repo, ollama):
        complete(repo, Generation("ollama", "qwen3:8b"), "s", [{"role": "user", "content": "q"}], "test")
        ollama.models.pop("qwen3:8b")
        with pytest.raises(LlmError) as error:
            complete(repo, Generation("ollama", "qwen3:8b"), "s", [{"role": "user", "content": "q"}], "test")
        assert error.value.code == "model_not_installed" and repo.usage()[-1]["error"] == "model_not_installed"
        assert ollama_api.model("qwen3:8b") is None              # and the list was dropped, so it is asked again

    def test_a_model_pulled_within_those_seconds_is_found(self, repo, ollama):
        assert ollama_api.model("qwen3:8b") is not None
        ollama.models["gemma3:4b"] = {"digest": "sha-gemma", "capabilities": ["completion"], "info": {}}
        assert ollama_api.model("gemma3:4b")["digest"] == "sha-gemma"

    def test_one_claude_client_per_key(self, monkeypatch, key_store):
        import anthropic

        made = []
        monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: made.append(kwargs) or object())
        assert claude_api._client() is not claude_api._client()     # no key: the SDK's own credentials, fresh
        key_store.set("anthropic_api_key", "sk-ant-one")
        first = claude_api._client()
        assert claude_api._client() is first
        key_store.set("anthropic_api_key", "sk-ant-two")
        assert claude_api._client() is not first and made[-1]["api_key"] == "sk-ant-two"
        assert len(made) == 4

    def test_time_estimates_read_the_usage_log_in_sql(self, repo):
        from ragstudio.core import experiments
        from ragstudio.core.evals import judge

        assert judge.seconds_per_call(repo, "api", "m") == judge.DEFAULT_SECONDS["api"]
        for ms, error in ((1000, None), (3000, None), (2000, None), (9000, "timeout"), (0, None)):
            repo.log_usage(provider="p", backend="ollama", model="m", purpose="answer", latency_ms=ms, error=error)
        repo.log_usage(provider="p", backend="ollama", model="m", purpose="embed", latency_ms=99000)
        assert judge.seconds_per_call(repo, "ollama", "m") == pytest.approx(2.0)   # failures, zeros, embeds left out

        assert experiments._embed_rate(repo, "e") == experiments.DEFAULT_EMBED_RATE
        repo.log_usage(provider="p", backend="ollama", model="e", purpose="embed", input_tokens=6000, latency_ms=2000)
        repo.log_usage(provider="p", backend="ollama", model="e", purpose="embed", input_tokens=9000, latency_ms=1,
                       error="ollama_down")
        assert experiments._embed_rate(repo, "e") == pytest.approx(3000)
