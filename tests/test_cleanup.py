"""Clean cache: orphaned vectors go, everything still asked for stays."""

from ragstudio.core import cleanup, ollama_api
from ragstudio.core.embed import cache
from tests.test_library import wait
from tests.test_pipeline import build, config, library, ollama  # noqa: F401 (fixtures)


def vectors(repo) -> int:
    return repo._one("SELECT COUNT(*) AS n FROM embeddings")["n"]


def clean(client) -> dict:
    job = wait(client, client.post("/api/embeddings/clean").json()["job"]["id"])
    assert job["status"] == "done", job
    return job["results"][0]


class TestClean:
    def test_removes_what_nothing_needs_and_keeps_the_rest(self, client, repo, library, ollama):
        cfg = config(chunking={"strategy": "recursive", "size": 30, "overlap": 0, "min_size": 0})
        assert build(client, cfg)["status"] == "done"
        kidney_chunks = len(repo.chunks(1, [library["ledviny.md"]]))
        assert kidney_chunks > 0
        set_id = repo.create_eval_set("s", None, {}, [])
        question = "What is the first phase of wound healing?"
        client.post(f"/api/evals/{set_id}/questions", json={"kind": "factual", "question": question, "evidence": [
            {"doc_id": library["wound.txt"], "quote": "Haemostasis is the first phase of wound healing."}]})
        cache.embed(repo, "bge-m3", [question], "query")
        cache.embed(repo, "bge-m3", ["A text nobody will ask for again."], "document")
        client.delete(f"/api/documents/{library['ledviny.md']}")
        before = vectors(repo)

        removed = clean(client)
        assert removed["vectors"] == kidney_chunks + 1 and removed["bytes"] > 0
        assert removed["models"] == 0 and removed["models_checked"] is True and removed["vacuumed"] is True
        assert vectors(repo) == before - kidney_chunks - 1
        # What stays is still a cache hit: nothing is embedded again.
        assert client.post("/api/index/status", json={"config": cfg}).json()["to_embed"] == 0
        assert cache.embed(repo, "bge-m3", [question], "query")[1] == 0
        assert clean(client)["vectors"] == 0

    def test_keeps_the_sentences_semantic_chunks_were_cut_at(self, client, repo, library, ollama):
        assert build(client, config(chunking={"strategy": "semantic"}))["status"] == "done"
        before = vectors(repo)
        assert before > len(repo.chunks(1))            # the sentences are cached besides the chunks
        assert clean(client)["vectors"] == 0 and vectors(repo) == before

    def test_drops_a_model_pulled_again_with_new_weights(self, client, repo, library, ollama):
        assert build(client, config())["status"] == "done"
        ollama.models["bge-m3:latest"]["digest"] = "sha-bge-2"
        ollama_api.forget()
        before = vectors(repo)
        removed = clean(client)
        assert removed["models"] == 1 and removed["vectors"] == before and vectors(repo) == 0
        assert repo.embedding_models() == []

    def test_with_ollama_off_no_model_is_dropped(self, repo, library, ollama):
        ollama.running = False
        assert cleanup.superseded_models(repo) is None

    def test_no_vacuum_while_a_question_is_answered(self, client, repo, library, ollama):
        # VACUUM holds up the writer; an answer's writes would time out behind it.
        assert build(client, config())["status"] == "done"
        jobs = client.app.state.jobs
        with jobs.reading():
            removed = cleanup.clean(repo, jobs.quiet)
        assert removed["vacuumed"] is False and removed["status"] == "done"
        assert cleanup.clean(repo, jobs.quiet)["vacuumed"] is True
