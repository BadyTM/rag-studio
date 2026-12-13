"""Talking to the local Ollama server: what is installed and what each model can do.

Model calls themselves live in core/llm/ollama.py (chat) and core/embed/ollama.py
(embeddings), where they are logged; this module only asks about models.
"""

import os
import threading
import time
from functools import lru_cache

import httpx

DEFAULT_URL = "http://127.0.0.1:11434"
TIMEOUT = httpx.Timeout(10.0, read=600.0)


class OllamaUnavailable(Exception):
    pass


def base_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "").strip()
    if not host:
        return DEFAULT_URL
    if not host.startswith("http"):
        host = "http://" + host
    return host.rstrip("/").replace("0.0.0.0", "127.0.0.1")


# One client for the process, kept open: making one costs about a quarter of a second
# (it loads the TLS certificates), a request on it a few milliseconds. httpx.Client is
# safe to share between threads.
_clients: dict[str, httpx.Client] = {}
_lock = threading.Lock()


# Tests replace this with a client on an httpx.MockTransport.
def client() -> httpx.Client:
    url = base_url()
    with _lock:
        if url not in _clients:
            _clients[url] = httpx.Client(base_url=url, timeout=TIMEOUT)
        return _clients[url]


def request(method: str, path: str, **kwargs) -> dict:
    try:
        response = client().request(method, path, **kwargs)
    except httpx.TransportError as error:
        raise OllamaUnavailable(str(error)) from error
    response.raise_for_status()
    return response.json()


def version() -> str | None:
    """Ollama's version, or None when it is not running."""
    try:
        return request("GET", "/api/version").get("version")
    except (OllamaUnavailable, httpx.HTTPError):
        return None


@lru_cache(maxsize=64)
def _show(name: str, digest: str) -> dict:
    return request("POST", "/api/show", json={"model": name})


# What is installed, asked again after this many seconds. Every chat and embedding call checks its
# model (and the digest its vectors are cached under), so a scoring job would otherwise ask
# /api/tags once per question. Kept short: a model pulled again gets a new digest, and vectors
# must not be filed under the old one for long.
TAGS_SECONDS = 5.0
_tags: dict[str, tuple[float, list[dict]]] = {}      # base url -> (when, models)


def forget() -> None:
    """Drops what is known about installed models; the next question asks Ollama."""
    with _lock:
        _tags.clear()
    _show.cache_clear()


def models(fresh: bool = True) -> list[dict]:
    """Installed models: name, digest, size, kind ('chat' | 'embedding'), context length, thinking.

    `fresh=False` accepts a list asked for less than TAGS_SECONDS ago."""
    url = base_url()
    if not fresh:
        with _lock:
            cached = _tags.get(url)
        if cached and time.monotonic() - cached[0] < TAGS_SECONDS:
            return cached[1]
    found = _list()
    with _lock:
        _tags[url] = (time.monotonic(), found)
    return found


def _list() -> list[dict]:
    found = []
    try:
        tags = request("GET", "/api/tags").get("models", [])
    except httpx.HTTPStatusError as error:       # a server that answers but cannot list is as good as down
        raise OllamaUnavailable(str(error)) from error
    for entry in tags:
        try:
            details = _show(entry["name"], entry.get("digest", ""))
        except httpx.HTTPStatusError:
            details = {}                         # listed without its capabilities rather than failing the list
        capabilities = set(details.get("capabilities") or [])
        info = details.get("model_info") or {}
        context = next((value for key, value in info.items() if key.endswith(".context_length")), None)
        dims = next((value for key, value in info.items() if key.endswith(".embedding_length")), None)
        found.append({
            "name": entry["name"],
            "digest": entry.get("digest", ""),
            "size": entry.get("size", 0),
            "family": (entry.get("details") or {}).get("family"),
            "parameters": (entry.get("details") or {}).get("parameter_size"),
            "kind": "embedding" if "embedding" in capabilities and "completion" not in capabilities else "chat",
            "context_length": context,
            "embedding_length": dims,
            "thinking": "thinking" in capabilities,
        })
    return sorted(found, key=lambda m: (m["kind"], m["name"]))


def model(name: str) -> dict | None:
    """One installed model by name (a bare name means its :latest tag). From the list of the last
    few seconds; a model not on it is looked for again, in case it was only just pulled."""
    wanted = {name, f"{name}:latest"}
    found = next((m for m in models(fresh=False) if m["name"] in wanted), None)
    return found or next((m for m in models() if m["name"] in wanted), None)
