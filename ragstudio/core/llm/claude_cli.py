"""Claude through the Claude Code CLI, paid by a subscription (as StudyApp's ClaudeCodeBackend).

One `claude -p` process per call, tools off, run in an empty folder of its
own so it neither reads a project nor answers like a coding assistant. The
prompt goes through stdin and the system prompt through a file: Windows cuts
a .cmd command line at 8191 characters, and a RAG prompt is longer than that.
Nothing is paid per call, so usage is logged as API-equivalent dollars only.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from ... import config
from .. import pricing
from . import Generation, LlmError, Reply

PROVIDER, BACKEND = "anthropic", "cli"
TIMEOUT_S = 300
MODEL_NAME = re.compile(r"[\w.:/@\[\]-]{1,200}")

NOT_AN_ASSISTANT = (
    "\n\nYou are not a coding assistant and you have no tools. Never mention files, projects, "
    "repositories or this session. Everything you need is in the message."
)


def find_claude() -> str | None:
    """The Claude Code executable, or None."""
    for name in ("claude.cmd", "claude.exe", "claude"):
        found = shutil.which(name)
        if found:
            return found
    npm_default = os.path.expandvars(r"%APPDATA%\npm\claude.cmd")
    return npm_default if os.path.exists(npm_default) else None


def session_dir() -> Path:
    """An empty but stable folder for the CLI to run in."""
    path = config.home() / "claude-session"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _prompt(messages: list[dict]) -> str:
    """The CLI takes one prompt, so earlier turns are written out above the last one."""
    if len(messages) == 1:
        return messages[0]["content"]
    turns = [f"{m['role'].upper()}:\n{m['content']}" for m in messages[:-1]]
    return "Conversation so far:\n\n" + "\n\n".join(turns) + "\n\nNow answer this:\n\n" + messages[-1]["content"]


def _tokens(usage: dict) -> dict:
    return {"input_tokens": usage.get("input_tokens", 0) or 0,
            "output_tokens": usage.get("output_tokens", 0) or 0,
            "cache_read_tokens": usage.get("cache_read_input_tokens", 0) or 0,
            "cache_write_tokens": usage.get("cache_creation_input_tokens", 0) or 0}


def complete(repo, generation: Generation, system: str, messages: list[dict], purpose: str,
             on_text=None) -> Reply:
    """One `claude -p` call. With `on_text`, the reply streams (stream-json with partial
    messages): `on_text(piece)` per piece of text, returning False to stop the process."""
    executable = find_claude()
    if executable is None:
        raise LlmError("cli_missing")
    # claude.cmd runs through cmd.exe, which Python does not escape for: a model name is
    # only ever letters, digits and a few separators ("opus", "claude-opus-5-5", "sonnet[1m]").
    if not MODEL_NAME.fullmatch(generation.model):
        raise LlmError("bad_model_name", model=generation.model)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False,
                                     dir=session_dir()) as handle:
        handle.write(system + NOT_AN_ASSISTANT)
        system_file = handle.name
    # No tools, and no MCP servers from the user's own configuration either.
    command = [executable, "-p", "--model", generation.model, "--system-prompt-file", system_file,
               "--tools", "", "--strict-mcp-config", "--no-session-persistence"]
    command += (["--output-format", "stream-json", "--verbose", "--include-partial-messages"] if on_text
                else ["--output-format", "json"])
    if generation.effort:
        command += ["--effort", generation.effort]

    started = time.perf_counter()

    def fail(code: str, **params) -> LlmError:
        repo.log_usage(provider=PROVIDER, backend=BACKEND, model=generation.model, purpose=purpose,
                       latency_ms=round((time.perf_counter() - started) * 1000), error=code)
        return LlmError(code, **params)

    try:
        if on_text:
            envelope = _stream(command, _prompt(messages), on_text, fail)
        else:
            process = _start(command)
            try:
                stdout, stderr = process.communicate(_prompt(messages), timeout=TIMEOUT_S)
            except subprocess.TimeoutExpired:
                _kill(process)
                try:
                    process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                raise fail("timeout")
            try:
                envelope = json.loads(stdout)
            except json.JSONDecodeError:
                raise fail("cli_failed", detail=(stderr or stdout or "").strip()[:300])
            if process.returncode != 0:
                envelope["is_error"] = True
    finally:
        try:
            os.remove(system_file)
        except OSError:
            pass
    latency = round((time.perf_counter() - started) * 1000)
    if envelope.get("is_error"):
        raise fail("cli_failed", detail=str(envelope.get("result", ""))[:300])

    tokens = _tokens(envelope.get("usage") or {})
    # The CLI reports what the call would have cost on the API; a price table may be newer.
    equivalent = envelope.get("total_cost_usd")
    if equivalent is None:
        equivalent = pricing.cost(generation.model, tokens["input_tokens"], tokens["output_tokens"],
                                  tokens["cache_read_tokens"], tokens["cache_write_tokens"])
    repo.log_usage(provider=PROVIDER, backend=BACKEND, model=generation.model, purpose=purpose,
                   api_equiv_usd=equivalent, latency_ms=latency, **tokens)
    return Reply(text=str(envelope.get("result", "")), backend=BACKEND, model=generation.model,
                 api_equiv_usd=equivalent, latency_ms=latency, stop_reason=envelope.get("stop_reason"), **tokens)


def _start(command: list[str]) -> subprocess.Popen:
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace", cwd=session_dir(),
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _kill(process) -> None:
    """Ends the CLI and everything it started. claude.cmd is cmd.exe running node: killing
    cmd.exe alone leaves node answering (and spending the subscription) with stdout still open."""
    if process.poll() is not None:
        return
    pid = getattr(process, "pid", None)
    if os.name == "nt" and pid:
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=10,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError):
            pass
    if process.poll() is None:
        process.kill()


def _stream(command: list[str], prompt: str, on_text, fail) -> dict:
    """Runs the CLI with stream-json output. Returns an envelope shaped like `--output-format json`'s:
    the final `result` event, or, when stopped, what was written so far with the usage known by then."""
    process = _start(command)
    timed_out = threading.Event()

    def kill() -> None:
        timed_out.set()
        _kill(process)

    timer = threading.Timer(TIMEOUT_S, kill)
    timer.start()
    # stderr is read as it comes: left in its pipe, a few KB of it would block the CLI
    # (and so this call) until the timeout. The tail is kept for the error message.
    errors: list[str] = []

    def drain() -> None:
        for line in process.stderr:
            errors.append(line)
            del errors[:-50]

    reader = threading.Thread(target=drain, name="claude-cli-stderr", daemon=True)
    reader.start()
    pieces: list[str] = []
    usage: dict = {}
    result = None
    try:
        process.stdin.write(prompt)
        process.stdin.close()
        for line in process.stdout:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "result":
                result = event
                continue
            inner = event.get("event") if event.get("type") == "stream_event" else None
            if not inner:
                continue
            if inner.get("type") == "message_start":
                usage = dict((inner.get("message") or {}).get("usage") or {})
            elif inner.get("type") == "content_block_delta" and (inner.get("delta") or {}).get("type") == "text_delta":
                piece = inner["delta"].get("text", "")
                pieces.append(piece)
                if on_text(piece) is False:
                    _kill(process)
                    text = "".join(pieces)
                    usage["output_tokens"] = max(usage.get("output_tokens", 0) or 0, round(len(text) / 4))
                    return {"result": text, "usage": usage, "stop_reason": "stopped"}
        process.wait()
    finally:
        timer.cancel()
        _kill(process)
        reader.join(2)
    if timed_out.is_set():
        raise fail("timeout")
    if result is None:
        raise fail("cli_failed", detail="".join(errors).strip()[-300:])
    if process.returncode not in (0, None):
        result["is_error"] = True
    return result
