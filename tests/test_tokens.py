"""Token estimates, measuring with Claude's counter, the usage log, the key, the Chunking Lab API."""

from types import SimpleNamespace

import pytest

from ragstudio.core import keys, tokens
from ragstudio.core.llm import LlmError, claude_api
from tests.test_library import upload, wait
from tests.pdfs import handbook


class FakeClaude:
    """Counts one token per 3 characters, plus 7 for the message around the text."""

    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail
        self.messages = SimpleNamespace(count_tokens=self.count_tokens)

    def count_tokens(self, model, messages):
        self.calls.append((model, messages))
        if self.fail:
            raise self.fail
        return SimpleNamespace(input_tokens=len(messages[0]["content"]) // 3 + 7)


@pytest.fixture
def claude(monkeypatch):
    fake = FakeClaude()
    monkeypatch.setattr(claude_api, "_client", lambda: fake)
    return fake


@pytest.fixture
def imported(client, tmp_path):
    job = wait(client, upload(client, ("Handbook.pdf", handbook(tmp_path / "b.pdf").read_bytes(), "application/pdf"))["id"])
    return job["results"][0]["id"]


class TestEstimates:
    def test_fallback_by_language(self):
        assert tokens.fallback_ratio("en") == 4.0
        assert tokens.fallback_ratio("cs") == 3.0
        assert tokens.fallback_ratio(None) == 3.5
        assert tokens.estimate(4000, 4.0) == 1000

    def test_short_text_is_measured_whole(self):
        assert tokens.sample("a b c", limit=100) == "a b c"

    def test_long_text_is_sampled_in_whole_words(self):
        content = " ".join(f"word{i}" for i in range(50_000))
        measured = tokens.sample(content, limit=10_000)
        assert 8_000 < len(measured) <= 10_000
        for part in measured.split("\n\n"):
            assert part.split()[0] in content.split() and part.split()[-1] in content.split()


class TestCalibrate:
    def test_measures_stores_and_logs(self, client, repo, imported, claude):
        before = client.get(f"/api/documents/{imported}").json()
        assert before["tokens_source"] == "estimate"

        result = client.post(f"/api/documents/{imported}/calibrate").json()
        assert result["source"] == "measured" and result["model"] == tokens.COUNT_MODEL
        # The fake counts chars // 3, so the ratio comes out at about 3 with the overhead removed.
        assert 2.9 < result["chars_per_token"] < 3.1

        # One call for the overhead, one for the text; both logged as free.
        assert [m[0]["content"] for _, m in claude.calls][0] == "."
        usage = repo.usage()
        assert [(u["purpose"], u["model"], u["cost_usd"], u["error"]) for u in usage] == [
            ("calibrate", tokens.COUNT_MODEL, 0, None)] * 2

        after = client.get(f"/api/documents/{imported}").json()
        assert after["tokens_source"] == "measured"
        assert after["tokens_est"] == round(after["char_count"] / result["chars_per_token"])
        listed = client.get("/api/documents").json()["documents"][0]
        assert listed["tokens_source"] == "measured"

    def test_failure_is_a_code_and_still_logged(self, client, repo, imported, monkeypatch):
        import anthropic
        import httpx2

        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages/count_tokens")
        error = anthropic.AuthenticationError("bad key", response=httpx2.Response(401, request=request), body=None)
        monkeypatch.setattr(claude_api, "_client", lambda: FakeClaude(fail=error))
        response = client.post(f"/api/documents/{imported}/calibrate")
        assert response.status_code == 502
        assert response.json()["code"] == "llm.auth_failed"
        assert [u["error"] for u in repo.usage()] == ["auth_failed"]

    def test_no_credentials(self, monkeypatch):
        import anthropic

        def refuse(**kwargs):
            raise anthropic.AnthropicError("no credentials")

        monkeypatch.setattr(anthropic, "Anthropic", refuse)
        with pytest.raises(LlmError) as error:
            claude_api._client()
        assert error.value.code == "no_credentials"

    def test_real_sdk_without_any_key(self, repo, monkeypatch, tmp_path):
        """No stored key, no environment key, no `ant` profile: the SDK raises TypeError
        at request time, before any network traffic. That must read as 'no credentials'."""
        for name in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_FEDERATION_RULE_ID"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        monkeypatch.setenv("APPDATA", str(tmp_path))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        with pytest.raises(LlmError) as error:
            claude_api.count_tokens(repo, tokens.COUNT_MODEL, "text")
        assert error.value.code == "no_credentials"
        assert [u["error"] for u in repo.usage()] == ["no_credentials"]

    def test_stored_key_is_used(self, monkeypatch, key_store):
        import anthropic

        seen = {}
        monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: seen.update(kwargs))
        keys.set_anthropic_key("  sk-ant-test  ")
        claude_api._client()
        assert seen["api_key"] == "sk-ant-test"


class TestKeys:
    def test_status_set_delete_never_echo(self, client, key_store):
        assert client.get("/api/keys").json() == {"anthropic": {"stored": False, "env": False}}
        response = client.put("/api/keys/anthropic", json={"value": "sk-ant-secret"})
        assert response.json() == {"anthropic": {"stored": True, "env": False}}
        assert "sk-ant-secret" not in response.text
        assert key_store.values == {keys.ANTHROPIC: "sk-ant-secret"}
        assert client.delete("/api/keys/anthropic").json()["anthropic"]["stored"] is False

    def test_empty_key_refused(self, client):
        assert client.put("/api/keys/anthropic", json={"value": "  "}).json()["code"] == "empty_key"

    def test_environment_key_counts(self, client, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
        assert client.get("/api/keys").json()["anthropic"]["env"] is True
        assert keys.anthropic_key() == "sk-env"


class TestChunksApi:
    def test_chunks_index_the_text_view(self, client, imported):
        options = "headers=true&dehyphenate=true&whitespace=true"
        content = client.get(f"/api/documents/{imported}/text?view=clean&{options}").json()["text"]
        result = client.get(f"/api/documents/{imported}/chunks?{options}&strategy=sentence&size=20&overlap=0&min_size=0").json()
        assert result["ratio"]["source"] == "estimate"
        assert result["stats"]["count"] == len(result["chunks"]) > 3
        pages = {c["page"] for c in result["chunks"]}
        assert pages == {1, 2, 3, 4}
        for c in result["chunks"]:
            body = content[c["start"]:c["end"]]
            assert body == body.strip() and c["chars"] == len(body)
            assert c["tokens"] == round(c["chars"] / result["ratio"]["chars_per_token"])

    def test_prefix_counts_toward_size(self, client, imported):
        result = client.get(f"/api/documents/{imported}/chunks?strategy=heading&size=100&overlap=0&min_size=0"
                            "&prepend_title=true&prepend_heading=true").json()
        first = result["chunks"][0]
        assert first["prefix"].startswith("ACME Handbook\n")     # the PDF's own title, not the file name
        assert first["chars"] == len(first["prefix"]) + first["end"] - first["start"]

    def test_invalid_parameters(self, client, imported):
        response = client.get(f"/api/documents/{imported}/chunks?size=100&overlap=90&unit=chars")
        assert response.status_code == 422
        assert response.json()["code"] == "overlap_out_of_range"

    def test_unknown_document(self, client):
        assert client.get("/api/documents/999/chunks").status_code == 404
