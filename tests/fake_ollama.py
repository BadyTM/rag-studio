"""A stand-in for the Ollama server, on an httpx.MockTransport.

Embeddings are hashed bags of words, so texts sharing words point the same
way: enough for retrieval tests to mean something. Chat answers whatever
`reply` is set to (or `respond(body)` returns, when set), streamed word by word
when asked to stream, and every request is recorded.
"""

import hashlib
import json
import re

import httpx
import numpy as np

from ragstudio.core.retrieve.bm25 import fold

DIMS = 64


def vector(text: str) -> list[float]:
    v = np.zeros(DIMS)
    for word in re.findall(r"\w+", fold(text.lower())):
        if len(word) > 2:
            v[int(hashlib.md5(word[:5].encode()).hexdigest(), 16) % DIMS] += 1
    return (v + 0.01).tolist()


class FakeOllama:
    def __init__(self):
        self.requests: list[tuple[str, dict]] = []
        self.models = {
            "bge-m3:latest": {"digest": "sha-bge-1", "capabilities": ["embedding"], "info": {"bert.context_length": 8192, "bert.embedding_length": DIMS}},
            "qwen3:8b": {"digest": "sha-qwen", "capabilities": ["completion", "thinking"], "info": {"qwen3.context_length": 40960}},
        }
        self.reply = "Haemostasis comes first [1]."
        self.respond = None
        self.running = True
        self.stream_error: str | None = None            # ends every streamed chat with this error line
        self.chat_errors: list[tuple[int, str]] = []    # (status, body) answered to the next chat calls

    def handler(self, request: httpx.Request) -> httpx.Response:
        if not self.running:
            raise httpx.ConnectError("connection refused", request=request)
        body = json.loads(request.content) if request.content else {}
        self.requests.append((request.url.path, body))
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.12.0"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": name, "digest": m["digest"], "size": 1000, "details": {"family": name.split(":")[0]}}
                for name, m in self.models.items()]})
        if path == "/api/show":
            m = self.models[body["model"]]
            return httpx.Response(200, json={"capabilities": m["capabilities"], "model_info": m["info"]})
        if path in ("/api/embed", "/api/chat") and body.get("model") not in self.models                 and f"{body.get('model')}:latest" not in self.models:
            # What Ollama answers for a model that is not (or no longer) pulled.
            return httpx.Response(404, json={"error": f'model "{body.get("model")}" not found, try pulling it first'})
        if path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [vector(t) for t in body["input"]],
                                             "prompt_eval_count": sum(len(t) // 4 for t in body["input"])})
        if path == "/api/chat":
            if self.chat_errors:
                status, error = self.chat_errors.pop(0)
                return httpx.Response(status, json={"error": error})
            text = self.respond(body) if self.respond else self.reply
            if body.get("stream"):
                words = re.findall(r"\S+\s*", text)
                lines = [json.dumps({"message": {"role": "assistant", "content": w}, "done": False}) for w in words]
                if self.stream_error:   # how Ollama fails once a stream has begun: status 200, an error line
                    lines.append(json.dumps({"error": self.stream_error}))
                else:
                    lines.append(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True,
                                             "prompt_eval_count": 900, "eval_count": len(words), "done_reason": "stop"}))
                return httpx.Response(200, content=("\n".join(lines) + "\n").encode())
            return httpx.Response(200, json={"message": {"role": "assistant", "content": text},
                                             "prompt_eval_count": 900, "eval_count": 12, "done_reason": "stop"})
        return httpx.Response(404, json={"error": "not found"})

    def calls(self, path: str) -> list[dict]:
        return [body for p, body in self.requests if p == path]
