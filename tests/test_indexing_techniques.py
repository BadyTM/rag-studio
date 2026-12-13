"""Index-time techniques: semantic chunking and contextual retrieval."""

import json

import pytest

from ragstudio.core import experiments, index, ollama_api, pipeline, semantic
from tests.test_pipeline import build, config, library, ollama  # noqa: F401  (fixtures)

TOPICS = ("Wound healing starts with haemostasis. Wound healing continues with inflammation. "
          "Wound healing then builds granulation tissue. Wound healing ends with remodelling scars. "
          "Ledviny filtrují krev a tvoří moč. Ledviny tvoří moč z krve. Ledviny vstřebávají vodu z moči zpět do krve. "
          "Ledviny řídí soli v krvi a moči.")
SITUATED = "Kontext: tato pasáž patří ke kapitole nefrologie."


def chunks_of(repo, cfg):
    return repo.chunks(index.chunk_set_id(repo, pipeline.normalize(cfg)))


class TestSemantic:
    def test_cuts_where_the_topic_changes(self, repo, ollama):
        found = semantic.breaks(repo, "bge-m3", TOPICS, 90)
        assert found == [TOPICS.index("Ledviny filtrují")]

    def test_short_texts_have_no_cuts(self, repo, ollama):
        assert semantic.breaks(repo, "bge-m3", "One sentence. Two.", 90) == []

    def test_builds_an_index_by_topic(self, client, repo, library, ollama):
        cfg = config(chunking={"strategy": "semantic", "size": 400, "min_size": 0, "unit": "chars"})
        job = build(client, cfg)
        assert [r["status"] for r in job["results"]] == ["done", "done"]
        assert len(chunks_of(repo, cfg)) >= 2
        # The sentences were embedded once; building again asks nothing.
        embeds = len(ollama.calls("/api/embed"))
        playground_cfg = {**cfg, "retrieval": {"top_k": 3}}
        build(client, playground_cfg)
        assert len(ollama.calls("/api/embed")) == embeds

    def test_a_model_pulled_again_cuts_again(self, client, repo, library, ollama):
        cfg = config(chunking={"strategy": "semantic", "size": 400, "min_size": 0, "unit": "chars"})
        build(client, cfg)
        normalized = pipeline.normalize(cfg)
        set_id = index.find_chunk_set_id(repo, normalized)
        assert {row["cut_digest"] for row in repo.chunk_set_documents(set_id).values()} == {"sha-bge-1"}
        assert index.stale_documents(repo, normalized, set_id) == []
        ollama.models["bge-m3:latest"]["digest"] = "sha-bge-2"
        ollama_api.forget()                # as after a few seconds: the list is asked for again
        assert len(index.stale_documents(repo, normalized, set_id)) == 2
        ollama.running = False             # unknown digest: what is built stays usable
        ollama_api.forget()
        assert index.stale_documents(repo, normalized, set_id) == []
        ollama.running = True
        assert [r["status"] for r in build(client, cfg)["results"]] == ["done", "done"]
        assert {row["cut_digest"] for row in repo.chunk_set_documents(set_id).values()} == {"sha-bge-2"}
        assert index.stale_documents(repo, normalized, set_id) == []

    def test_other_strategies_ask_ollama_nothing_about_staleness(self, client, repo, library, ollama):
        cfg = pipeline.normalize(config(retrieval={"method": "bm25"}))
        build(client, cfg)
        ollama.running = False
        assert index.stale_documents(repo, cfg, index.find_chunk_set_id(repo, cfg)) == []

    def test_the_embedding_model_belongs_to_a_semantic_index_only(self):
        semantic_cfg = pipeline.normalize({"chunking": {"strategy": "semantic"}})
        other = pipeline.normalize({"chunking": {"strategy": "semantic"}, "embedding": {"model": "nomic"}})
        assert pipeline.chunk_set_key(semantic_cfg)[0] != pipeline.chunk_set_key(other)[0]
        plain = pipeline.normalize({})
        assert pipeline.chunk_set_key(plain)[0] == pipeline.chunk_set_key({**plain, "embedding": {"model": "nomic"}})[0]

    def test_indexes_made_before_keep_their_identity(self):
        defaults = pipeline.normalize({})
        chunking_before = {k: v for k, v in defaults["chunking"].items() if k != "breakpoint"}
        before = json.dumps({"parsing": defaults["parsing"], "chunking": chunking_before},
                            sort_keys=True, separators=(",", ":"))
        assert pipeline.chunk_set_key(defaults)[1] == before

    def test_the_lab_previews_it(self, client, library, ollama):
        doc_id = library["wound.txt"]
        r = client.get(f"/api/documents/{doc_id}/chunks", params={"strategy": "semantic", "size": 400, "unit": "chars",
                                                                 "min_size": 0, "overlap": 0})
        assert r.status_code == 200 and r.json()["stats"]["count"] >= 1
        ollama.running = False
        ollama_api.forget()                # as after a few seconds: the list is asked for again
        r = client.get(f"/api/documents/{doc_id}/chunks", params={"strategy": "semantic", "size": 300, "unit": "chars"})
        assert r.status_code == 409 and r.json()["code"].startswith("embed.")


class TestContextual:
    def test_each_chunk_is_situated_and_searched_with_it(self, client, repo, library, ollama):
        ollama.respond = lambda body: (SITUATED if "situating one passage" in body["messages"][0]["content"]
                                       else "Odpověď [1].")
        cfg = config(contextual={"method": "llm"}, retrieval={"method": "bm25", "top_k": 1})
        build(client, cfg)
        chunks = chunks_of(repo, cfg)
        situating = [c for c in ollama.calls("/api/chat") if "situating one passage" in c["messages"][0]["content"]]
        assert len(situating) == len(chunks) and all(SITUATED in c["prefix"] for c in chunks)
        assert "Passage:" in situating[0]["messages"][1]["content"] and situating[0]["options"]["num_ctx"] == 8192
        # "nefrologie" is only in the notes the model wrote, yet finds the kidney chunk ...
        result = client.post("/api/playground/run", json={"config": cfg, "question": "nefrologie kapitola"}).json()
        assert result["retrieved"][0]["filename"] == "ledviny.md"
        # ... and the answer is given the document's text only.
        assert SITUATED not in result["prompt"]["user"]

        build(client, {**cfg, "retrieval": {"method": "bm25", "top_k": 3}})       # same index
        again = [c for c in ollama.calls("/api/chat") if "situating one passage" in c["messages"][0]["content"]]
        assert len(again) == len(situating)

    def test_a_failed_model_fails_the_document(self, client, library, ollama):
        cfg = config(contextual={"method": "llm"}, retrieval={"method": "bm25"})
        ollama.models.pop("qwen3:8b")
        job = build(client, cfg)
        assert {r["status"] for r in job["results"]} == {"failed"}

    def test_not_on_the_paid_api(self):
        with pytest.raises(pipeline.ConfigError):
            pipeline.normalize({"contextual": {"method": "llm", "backend": "api", "model": "claude-haiku-5-5"}})

    def test_sweeps(self):
        base = config()
        runs = experiments.expand(base, {"contextual.method": ["none", "llm"]})["runs"]
        assert len(runs) == 2
        # The threshold only matters to semantic chunking.
        assert len(experiments.expand(base, {"chunking.breakpoint": [80, 95]})["runs"]) == 1
        semantic_base = {**base, "chunking": {**base["chunking"], "strategy": "semantic"}}
        assert len(experiments.expand(semantic_base, {"chunking.breakpoint": [80, 95]})["runs"]) == 2
