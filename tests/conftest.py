import pytest
from fastapi.testclient import TestClient

from ragstudio.api import TOKEN_HEADER
from ragstudio.core import keys
from ragstudio.app import create_app
from ragstudio.db import migrate
from ragstudio.db.repo import Repo
from ragstudio.db.writer import Writer

TOKEN = "test-token"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Every test gets its own data folder; nothing touches the real one."""
    monkeypatch.setenv("RAGSTUDIO_HOME", str(tmp_path))
    return tmp_path


class MemoryKeyStore:
    def __init__(self):
        self.values = {}

    def get(self, name):
        return self.values.get(name)

    def set(self, name, value):
        self.values[name] = value

    def delete(self, name):
        self.values.pop(name, None)


@pytest.fixture(autouse=True)
def key_store(monkeypatch):
    """Keys go to a dict, never to the real Windows Credential Manager."""
    store = MemoryKeyStore()
    monkeypatch.setattr(keys, "store", store)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return store


@pytest.fixture(autouse=True)
def fresh_model_caches():
    """What one test's fake Ollama or Claude client left cached is not seen by the next."""
    from ragstudio.core import ollama_api
    from ragstudio.core.llm import claude_api

    ollama_api.forget()
    claude_api._clients.clear()
    yield
    ollama_api.forget()
    claude_api._clients.clear()


@pytest.fixture
def writer(home):
    writer = Writer(home / "test.db").start()
    writer.write(migrate.apply)
    yield writer
    writer.stop()


@pytest.fixture
def repo(writer):
    return Repo(writer.path, writer)


@pytest.fixture
def client(repo):
    """An API client that sends the token, as the app's window does."""
    with TestClient(create_app(repo, TOKEN), headers={TOKEN_HEADER: TOKEN}) as client:
        yield client


@pytest.fixture
def anonymous(repo):
    """An API client without the token, as any other local web page would be."""
    with TestClient(create_app(repo, TOKEN)) as client:
        yield client
