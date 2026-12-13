"""Ask mode: streaming backends, conversations, condensing follow-ups, not found, stop, routing by summaries."""

import io
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from ragstudio.core import chat, index, pipeline, summaries
from ragstudio.core.llm import Generation, LlmError, claude_api, claude_cli, complete
from ragstudio.core.retrieve.search import rank
from tests.fake_ollama import vector
from tests.test_library import wait
from tests.test_pipeline import build, config, library, ollama  # noqa: F401 (fixtures)


def events(response) -> list[dict]:
    assert response.status_code == 200, response.text
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def kind(found: list[dict], name: str) -> list[dict]:
    return [e for e in found if e["type"] == name]


def is_condense(body: dict) -> bool:
    return "rewrite the last question" in body["messages"][0]["content"]


@pytest.fixture
def conversation(client, library, ollama):
    cfg = config()
    build(client, cfg)
    return client.post("/api/conversations", json={"config": cfg}).json()["conversation"]


def ask(client, conversation, question, **extra):
    return events(client.post(f"/api/conversations/{conversation['id']}/ask", json={"question": question, **extra}))


class TestStreaming:
    def test_an_api_stream_that_fails_partway_logs_what_it_spent(self, repo, monkeypatch):
        from types import SimpleNamespace as NS
        usage = NS(input_tokens=4000, cache_read_input_tokens=0, cache_creation_input_tokens=0)

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def __iter__(self):
                yield NS(type="message_start", message=NS(usage=usage))
                yield NS(type="content_block_delta", delta=NS(type="text_delta", text="x" * 400))
                raise RuntimeError("connection dropped")

        client = NS(messages=NS(stream=lambda **request: Stream()))
        monkeypatch.setattr(claude_api, "_client", lambda: client)
        with pytest.raises(LlmError):
            complete(repo, Generation("api", "claude-opus-5-5"), "s", [{"role": "user", "content": "q"}], "test",
                     on_text=lambda piece: True)
        logged = repo.usage()[-1]
        assert logged["error"] and (logged["input_tokens"], logged["output_tokens"]) == (4000, 100)
        assert logged["cost_usd"] > 0

    @pytest.mark.parametrize(("error", "code"), [("model runner has unexpectedly stopped", "ollama_error"),
                                                 ("CUDA error: out of memory", "out_of_memory")])
    def test_an_ollama_error_after_the_stream_began_is_a_failure_not_a_short_answer(self, repo, ollama, error, code):
        ollama.reply, ollama.stream_error = "Partial answer", error
        with pytest.raises(LlmError) as raised:
            complete(repo, Generation("ollama", "qwen3:8b"), "s", [{"role": "user", "content": "q"}], "test",
                     on_text=lambda piece: True)
        assert raised.value.code == code and repo.usage()[-1]["error"] == code

    def test_ollama_streams_and_can_be_stopped(self, repo, ollama):
        ollama.reply = "one two three four five six"
        pieces = []
        reply = complete(repo, Generation("ollama", "qwen3:8b"), "s", [{"role": "user", "content": "q"}], "test",
                         on_text=pieces.append)
        assert "".join(pieces) == reply.text == "one two three four five six" and reply.stop_reason == "stop"
        assert ollama.calls("/api/chat")[-1]["stream"] is True

        pieces = []
        reply = complete(repo, Generation("ollama", "qwen3:8b"), "s", [{"role": "user", "content": "q"}], "test",
                         on_text=lambda p: pieces.append(p) or len(pieces) < 2)
        assert reply.text == "one two " and reply.stop_reason == "stopped" and reply.input_tokens > 0
        assert repo.usage()[-1]["purpose"] == "test"

    def test_cli_stream_json_is_read_and_mcp_servers_are_off(self, repo, monkeypatch):
        lines = [
            {"type": "system", "subtype": "init"},
            {"type": "stream_event", "event": {"type": "message_start", "message": {"usage": {"input_tokens": 5}}}},
            {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hello "}}},
            {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "there"}}},
            {"type": "result", "result": "Hello there", "stop_reason": "end_turn", "total_cost_usd": 0.001,
             "usage": {"input_tokens": 5, "output_tokens": 2, "cache_read_input_tokens": 100}},
        ]
        commands = []

        class FakeProcess:
            def __init__(self, command, **kwargs):
                commands.append(command)
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("".join(json.dumps(line) + "\n" for line in lines))
                self.stderr = io.StringIO()
                self.returncode = None

            def wait(self):
                self.returncode = 0

            def poll(self):
                return self.returncode

            def kill(self):
                self.returncode = -9

        monkeypatch.setattr(claude_cli, "find_claude", lambda: "claude")
        monkeypatch.setattr(claude_cli.subprocess, "Popen", FakeProcess)
        pieces = []
        reply = complete(repo, Generation("cli", "claude-haiku-5-5"), "s", [{"role": "user", "content": "q"}], "test",
                         on_text=pieces.append)
        assert pieces == ["Hello ", "there"] and reply.text == "Hello there" and reply.api_equiv_usd == 0.001
        assert "--strict-mcp-config" in commands[0] and "stream-json" in commands[0]

        pieces = []
        reply = complete(repo, Generation("cli", "claude-haiku-5-5"), "s", [{"role": "user", "content": "q"}], "test",
                         on_text=lambda p: (pieces.append(p), False)[1])
        assert reply.text == "Hello " and reply.stop_reason == "stopped" and reply.input_tokens == 5


    def test_cli_stream_failure_reports_the_end_of_a_long_stderr(self, repo, monkeypatch):
        # stderr is drained while stdout is read, so a chatty CLI cannot block on a full pipe.
        class FailingProcess:
            def __init__(self, command, **kwargs):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("not json\n")
                self.stderr = io.StringIO("noise\n" * 5000 + "Error: model not found\n")
                self.returncode = None

            def wait(self):
                self.returncode = 1

            def poll(self):
                return self.returncode

            def kill(self):
                self.returncode = -9

        monkeypatch.setattr(claude_cli, "find_claude", lambda: "claude")
        monkeypatch.setattr(claude_cli.subprocess, "Popen", FailingProcess)
        with pytest.raises(LlmError) as error:
            complete(repo, Generation("cli", "claude-haiku-5-5"), "s", [{"role": "user", "content": "q"}], "test",
                     on_text=lambda p: True)
        assert error.value.code == "cli_failed" and error.value.params["detail"].endswith("Error: model not found")


    @pytest.mark.skipif(os.name != "nt", reason="claude.cmd is a Windows wrapper")
    @pytest.mark.parametrize("mode", ["stop", "stream_timeout", "timeout"])
    def test_cli_behind_a_cmd_wrapper_is_killed_with_everything_it_started(self, repo, monkeypatch, tmp_path, mode):
        # The npm install is claude.cmd: cmd.exe running node. Killing cmd.exe alone leaves the
        # grandchild answering, holding stdout open until it is done.
        delta = {"type": "stream_event", "event": {"type": "content_block_delta",
                                                   "delta": {"type": "text_delta", "text": "Hi"}}}
        (tmp_path / "slow.py").write_text(
            f"import os, pathlib, time\npathlib.Path({str(tmp_path / 'pid')!r}).write_text(str(os.getpid()))\n"
            f"print({json.dumps(json.dumps(delta))}, flush=True)\ntime.sleep(30)\nprint('late', flush=True)\n")
        wrapper = tmp_path / "claude.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{tmp_path / "slow.py"}"\r\n')
        monkeypatch.setattr(claude_cli, "find_claude", lambda: str(wrapper))
        monkeypatch.setattr(claude_cli, "TIMEOUT_S", 1)
        started = time.perf_counter()
        call = lambda **extra: complete(repo, Generation("cli", "claude-haiku-5-5"), "s",
                                        [{"role": "user", "content": "q"}], "test", **extra)
        if mode == "stop":
            assert call(on_text=lambda piece: False).stop_reason == "stopped"
        else:
            with pytest.raises(LlmError) as error:
                call(on_text=lambda piece: True) if mode == "stream_timeout" else call()
            assert error.value.code == "timeout"
        assert time.perf_counter() - started < 15
        pid = (tmp_path / "pid").read_text()
        for _ in range(50):  # the innermost process, not just cmd.exe, is gone
            listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
            if pid not in listed:
                break
            time.sleep(0.1)
        assert pid not in listed


class TestAsk:
    def test_a_question_holds_off_deletes_until_it_is_answered_or_refused(self, client, conversation, ollama):
        jobs = client.app.state.jobs
        seen = []
        ollama.respond = lambda body: seen.append(jobs._readers) or "Haemostasis comes first [1]."
        assert kind(ask(client, conversation, "What is the first phase of wound healing?"), "done")
        assert seen and all(n == 1 for n in seen) and jobs._readers == 0
        ollama.running = False                       # refused before the answer: released as well
        client.post(f"/api/conversations/{conversation['id']}/ask", json={"question": "Again?"})
        assert jobs._readers == 0

    def test_answer_streams_cites_and_is_stored(self, client, repo, conversation, ollama):
        found = ask(client, conversation, "What is the first phase of wound healing?")
        assert [e["type"] for e in found][0] == "sources" and kind(found, "delta")
        assert "".join(e["text"] for e in kind(found, "delta")) == "Haemostasis comes first [1]."
        done = kind(found, "done")[0]
        message = done["message"]
        assert message["status"] == "done" and message["standalone"] is None
        assert message["citations"][0]["filename"] == "wound.txt" and message["citations"][0]["page"] == 1
        assert message["sources"][0]["n"] == 1 and message["sources"][0]["body"]
        assert message["meta"]["tokens_out"] > 0 and message["meta"]["model"] == "qwen3:8b"
        assert done["conversation"]["title"] == "What is the first phase of wound healing?"
        stored = client.get(f"/api/conversations/{conversation['id']}").json()["messages"]
        assert [m["role"] for m in stored] == ["user", "assistant"] and stored[1] == message

    def test_follow_up_is_condensed_with_the_history(self, client, conversation, ollama):
        ask(client, conversation, "What do the kidneys do?")
        ollama.respond = lambda body: ("Co tubuly ledvin vstřebávají zpět do krve?" if is_condense(body)
                                       else "Tubuly vstřebávají vodu [1].")
        found = ask(client, conversation, "And what do they reabsorb?")
        assert kind(found, "condensed")[0]["question"] == "Co tubuly ledvin vstřebávají zpět do krve?"
        condense = next(b for b in ollama.calls("/api/chat") if is_condense(b))
        assert "USER: What do the kidneys do?" in condense["messages"][1]["content"]
        assert "ASSISTANT: Haemostasis comes first" in condense["messages"][1]["content"]   # citations stripped
        assert "[1]" not in condense["messages"][1]["content"].split("Last question")[0]
        message = kind(found, "done")[0]["message"]
        assert message["standalone"] == "Co tubuly ledvin vstřebávají zpět do krve?"
        assert [s["stage"] for s in message["meta"]["stages"]][0] == "condense"
        assert message["citations"][0]["filename"] == "ledviny.md"

        # a "rewrite" that only adds a question mark is the user's own question, not shown as a rewrite
        ollama.respond = lambda body: "and what are GLIAL cells?" if is_condense(body) else "Glia [1]."
        found = ask(client, conversation, "And what are glial cells")
        assert kind(found, "condensed")[0]["question"] == "And what are glial cells"
        assert kind(found, "done")[0]["message"]["standalone"] is None

    def test_not_found_lists_the_closest_passages(self, client, conversation, ollama):
        ollama.reply = "NOT_FOUND"
        message = kind(ask(client, conversation, "Who painted the Mona Lisa?"), "done")[0]["message"]
        assert message["status"] == "not_found" and message["text"] == "" and message["citations"] == []
        assert message["sources"] and all(p["filename"] for p in message["closest"])

    def test_stopping_keeps_what_was_written(self, repo, conversation, ollama):
        ollama.reply = "Haemostasis comes first and then inflammation follows [1]."
        written = []

        def emit(event):
            if event["type"] == "delta":
                written.append(event["text"])

        message = chat.ask(repo, repo.conversation(conversation["id"]), "Which phase is first?", emit,
                           stopped=lambda: len(written) >= 3)
        assert message["status"] == "stopped" and message["text"] == "Haemostasis comes first"
        # a stopped answer is not history a follow-up is condensed with
        assert chat.history(repo.messages(conversation["id"]), 3) == []

    def test_refused_before_storing_anything(self, client, repo, library, ollama, monkeypatch):
        conversation = client.post("/api/conversations", json={"config": config()}).json()["conversation"]
        response = client.post(f"/api/conversations/{conversation['id']}/ask", json={"question": "x"})
        assert response.status_code == 409 and response.json()["code"] == "index_not_built"
        assert repo.messages(conversation["id"]) == []
        response = client.post(f"/api/conversations/{conversation['id']}/ask", json={"question": "  "})
        assert response.status_code == 422 and response.json()["code"] == "empty_question"

        build(client, config())
        client.put(f"/api/conversations/{conversation['id']}", json={"generation": {"backend": "api", "model": "claude-haiku-5-5"}})
        monkeypatch.setattr(claude_api, "count_prompt", lambda repo, model, system, messages: 1500)
        response = client.post(f"/api/conversations/{conversation['id']}/ask", json={"question": "wound healing"})
        assert response.status_code == 409 and response.json()["code"] == "confirm_required"
        assert response.json()["params"]["estimate"]["cost_max_usd"] > 0
        assert repo.messages(conversation["id"]) == []

    def test_llm_failure_is_a_failed_message(self, client, conversation, ollama):
        ollama.models.pop("qwen3:8b")
        message = kind(ask(client, conversation, "wound healing"), "done")[0]["message"]
        assert message["status"] == "failed" and message["error_code"] == "llm.model_not_installed"
        assert message["meta"]["stages"][-1] == {"stage": "answer", "status": "failed"}

    def test_a_failed_rewrite_is_a_failed_condense_not_a_failed_answer(self, client, conversation, ollama):
        ask(client, conversation, "What do the kidneys do?")
        ollama.chat_errors = [(400, "bad request")]          # the next chat call is the rewrite
        message = kind(ask(client, conversation, "And what do they reabsorb?"), "done")[0]["message"]
        assert message["status"] == "failed" and message["error_code"] == "llm.ollama_error"
        assert message["meta"]["stages"] == [{"stage": "condense", "status": "failed"}]


class TestConversations:
    def test_active_config_edit_search_delete(self, client, repo, library, ollama):
        assert client.post("/api/conversations", json={}).json()["conversation"]["label"] == "defaults"
        active = {"config": pipeline.normalize(config(retrieval={"top_k": 3})), "label": "Sweep #4"}
        repo.set_setting("pipeline.active", active)
        made = client.post("/api/conversations", json={}).json()["conversation"]
        assert made["label"] == "Sweep #4" and made["config"]["retrieval"]["top_k"] == 3 and made["doc_ids"] is None

        edited = client.put(f"/api/conversations/{made['id']}", json={
            "title": "  Kidneys  ", "doc_ids": [library["ledviny.md"], 999],
            "generation": {"backend": "cli", "model": "claude-haiku-5-5"}}).json()["conversation"]
        assert edited["title"] == "Kidneys" and edited["doc_ids"] == [library["ledviny.md"]]
        assert edited["config"]["generation"]["backend"] == "cli" and edited["config"]["retrieval"]["top_k"] == 3
        everything = client.put(f"/api/conversations/{made['id']}", json={"all_documents": True}).json()["conversation"]
        assert everything["doc_ids"] is None
        assert client.put(f"/api/conversations/{made['id']}", json={"doc_ids": [999]}).json()["code"] == "no_documents"

        repo.add_message(made["id"], "user", "Co dělají ledviny?")
        assert [c["id"] for c in client.get("/api/conversations", params={"q": "ledviny"}).json()["conversations"]] == [made["id"]]
        assert [c["id"] for c in client.get("/api/conversations", params={"q": "kidneys"}).json()["conversations"]] == [made["id"]]
        assert client.get("/api/conversations", params={"q": "nothing like it"}).json()["conversations"] == []
        assert client.delete(f"/api/conversations/{made['id']}").json() == {"deleted": made["id"]}
        assert repo.messages(made["id"]) == []

    def test_search_matches_percent_and_underscore_literally(self, client, repo):
        snake = repo.create_conversation("about snake_case", pipeline.defaults(), "defaults", None)
        repo.create_conversation("about snakecase", pipeline.defaults(), "defaults", None)
        percent = repo.create_conversation("rose 50% today", pipeline.defaults(), "defaults", None)
        found = lambda q: [c["id"] for c in client.get("/api/conversations", params={"q": q}).json()["conversations"]]
        assert found("snake_case") == [snake] and found("50%") == [percent] and found("%") == [percent]

    def test_condense_helpers(self):
        assert chat.clean_condensed('Question: "Co tvoří ledviny?"\nextra', "x") == "Co tvoří ledviny?"
        assert chat.clean_condensed("  ", "original?") == "original?"
        assert chat.title_of("a " * 100).endswith("…") and len(chat.title_of("a " * 100)) == 80

    def test_a_long_history_leaves_out_its_oldest_turns_so_the_rewrite_still_fits(self, repo, ollama):
        pairs = [(f"question {i}?", f"answer {i} " + "x" * 2000) for i in range(20)]   # history_turns at its maximum
        system, messages = chat.condense_prompt(pairs, "And then?")
        content = messages[0]["content"]
        assert "question 19?" in content and "question 0?" not in content
        generation = chat.condense_generation({}, {"generation": {"backend": "ollama", "model": "qwen3:8b"}})
        assert complete(repo, generation, system, messages, "condense").text   # not refused as prompt_too_long
        short = pairs[:2]
        assert chat.condense_prompt(short, "q")[1][0]["content"].count("USER:") == 2


class TestRouting:
    def test_rank_within_a_subset(self):
        vectors = np.eye(4)
        params = {"method": "dense", "top_k": 2, "min_score": 0.0, "mmr": False}
        ranked = rank("q", np.array([1.0, 0.9, 0.0, 0.0]), vectors, None, params, subset=[1, 2, 3])
        assert [r["index"] for r in ranked if r["used"]] == [1, 2]

    def test_summaries_then_routing_searches_the_nearest_document(self, client, repo, library, ollama):
        ollama.respond = lambda body: ("Ledviny filtrují krev, glomerulus, tubuly a moč." if "ledviny" in body["messages"][1]["content"].lower()
                                       else "Wound healing: haemostasis, inflammation, proliferation, fibroblasts.")
        estimate = client.post("/api/summaries/estimate", json={}).json()
        assert estimate["calls"] == 2 and estimate["cost_usd"] == 0
        job = wait(client, client.post("/api/summaries/build", json={}).json()["job"]["id"])
        assert [r["status"] for r in job["results"]] == ["done", "done"]
        found = client.get("/api/summaries").json()["summaries"]
        assert found[str(library["ledviny.md"])]["summary"].startswith("Ledviny")
        assert client.post("/api/summaries/build", json={}).json()["code"] == "nothing_to_summarize"

        cfg = config(routing={"top_n": 1}, retrieval={"top_k": 6})      # more than the kidney text has chunks
        build(client, cfg)
        ollama.respond = None
        conversation = client.post("/api/conversations", json={"config": cfg}).json()["conversation"]
        message = kind(ask(client, conversation, "Co dělají ledviny a glomerulus?"), "done")[0]["message"]
        route = next(s for s in message["meta"]["stages"] if s["stage"] == "route")
        assert route["status"] == "done" and route["documents"] == 1 and route["of"] == 2
        kidney_chunks = len(repo.chunks(index.chunk_set_id(repo, pipeline.normalize(cfg)), [library["ledviny.md"]]))
        retrieve = next(s for s in message["meta"]["stages"] if s["stage"] == "retrieve")
        assert retrieve["candidates"] == kidney_chunks
        assert {s["filename"] for s in message["sources"]} == {"ledviny.md"}

    def test_documents_without_a_summary_are_never_routed_away(self, repo, library, ollama):
        repo.store_summary(library["wound.txt"], "m", "Wound healing phases.")
        repo.store_summary(library["ledviny.md"], "m", "Ledviny a moč.")
        extra = max(library.values()) + 100           # an id with no summary
        routed = summaries.route(repo, "bge-m3", np.array(vector("ledviny")),
                                 [library["wound.txt"], library["ledviny.md"], extra], 1)
        assert routed["routed"] and routed["chosen"] == [library["ledviny.md"]] and extra in routed["doc_ids"]
