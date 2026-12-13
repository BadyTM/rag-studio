"""Query-time retrieval techniques that ask a model.

Multi-query writes other ways to ask the question and searches them all; HyDE
writes a passage that might answer it and searches with that as well. LLM
rerank has the model order what retrieval found. All three use the answer
model of the configuration, deterministically, and keep each reply in the
`rewrites` table keyed by (model, prompt): asking the same thing again, in a
sweep or a second scoring, reuses it.
"""

import hashlib
import json
import re

from .llm import HELPER_EFFORT, Generation, complete, json_object, output_room

TRANSFORMS = ("none", "multi", "hyde")
RERANKS = ("none", "llm")

MULTI_SYSTEM = """You help search a library of documents. Write {n} other search queries for the user's question: the same request in different words.

Vary them: synonyms, the technical term and the everyday one, a broader and a narrower wording. Keep each one a single line, in the language of the question. Do not answer the question.

Reply with JSON only: {{"queries": ["...", "..."]}}"""

HYDE_SYSTEM = """You help search a library of documents. Write a short passage, 3 to 5 sentences, that could appear in lecture notes or a textbook and answers the user's question.

It is only used to find similar passages and is never shown, so write a plausible passage even when unsure of the facts. Use the language of the question. Reply with the passage only."""

RERANK_SYSTEM = """You rank passages by how useful they are for answering a question. Read the question and the numbered passages, then list the numbers of the {k} most useful passages, most useful first.

A passage is useful when it contains facts that answer the question, not when it merely shares words with it.

Reply with JSON only: {{"order": [3, 1, 2]}}"""

CONTEXT_SYSTEM = """You help search a document by situating one passage of it. From the document's title, the section and the text around the passage, write one or two sentences saying what the passage is about and where it belongs: the topic, the chapter, what it explains or lists.

Name the subject explicitly, even when the passage only says "it" or "this". Use the language of the document. Reply with the sentences only."""

CONTEXT_USER = "Document: {title}\nSection: {heading}\n\nText around the passage:\n{around}\n\nPassage:\n{passage}"
CONTEXT_AROUND_CHARS = 2000      # on each side of the passage
CONTEXT_MAX_TOKENS = 160
CONTEXT_NUM_CTX = 8192
CONTEXT_NOTE_CHARS = 500

TRANSFORM_MAX_TOKENS = 400
RERANK_MAX_TOKENS = 200
# Tokens of instructions around the passages in a rerank prompt, and the most of each passage shown.
RERANK_OVERHEAD_TOKENS = 600
RERANK_PASSAGE_CHARS = 4000
# Ollama's window for a rerank, at least: twenty whole chunks of 512 tokens need about this much.
RERANK_NUM_CTX = 16384
CHARS_PER_TOKEN = 3.0          # cautious: Czech takes more tokens per character than English


def generation(config: dict, max_tokens: int, num_ctx: int | None = None) -> Generation:
    """The configuration's answer model, short and deterministic."""
    g = config["generation"]
    return Generation(backend=g["backend"], model=g["model"], max_tokens=output_room(g["backend"], max_tokens),
                      effort=HELPER_EFFORT, num_ctx=num_ctx or g["num_ctx"],
                      temperature=0.0 if g["backend"] == "ollama" else None)


def rerank_num_ctx(config: dict) -> int:
    return max(config["generation"]["num_ctx"], RERANK_NUM_CTX)


def _ask(repo, generation_: Generation, system: str, user: str, purpose: str) -> tuple[str, bool]:
    """(reply text, whether it was reused). Raises LlmError."""
    model = f"{generation_.backend}:{generation_.model}"
    digest = hashlib.sha256(json.dumps([purpose, system, user], ensure_ascii=False).encode()).hexdigest()
    cached = repo.rewrite(model, digest)
    if cached is not None:
        return cached, True
    reply = complete(repo, generation_, system, [{"role": "user", "content": user}], purpose=purpose)
    repo.store_rewrite(model, digest, reply.text)
    return reply.text, False


def situate(repo, contextual: dict, title: str, heading: str | None, text: str, start: int, end: int) -> str:
    """One or two sentences placing text[start:end] in its document (contextual retrieval),
    kept per (model, prompt) like every reply here. Raises LlmError."""
    generation_ = Generation(backend=contextual["backend"], model=contextual["model"],
                             max_tokens=output_room(contextual["backend"], CONTEXT_MAX_TOKENS),
                             effort=HELPER_EFFORT, num_ctx=CONTEXT_NUM_CTX, temperature=0.0 if contextual["backend"] == "ollama" else None)
    around = (text[max(0, start - CONTEXT_AROUND_CHARS):start] + " […] "
              + text[end:end + CONTEXT_AROUND_CHARS])
    user = CONTEXT_USER.format(title=title, heading=heading or "—", around=" ".join(around.split()),
                               passage=text[start:end].strip())
    note, _ = _ask(repo, generation_, CONTEXT_SYSTEM, user, "contextual")
    return " ".join(note.split())[:CONTEXT_NOTE_CHARS]


def _same(a: str, b: str) -> bool:
    return re.findall(r"\w+", a.casefold()) == re.findall(r"\w+", b.casefold())


def queries(repo, config: dict, question: str) -> tuple[list[str], bool]:
    """(the question first, then what the transform adds; reused). Raises LlmError."""
    q = config["query"]
    if q["transform"] == "none":
        return [question], True
    if q["transform"] == "hyde":
        text, reused = _ask(repo, generation(config, TRANSFORM_MAX_TOKENS), HYDE_SYSTEM, question, "hyde")
        passage = " ".join(text.split())
        return ([question, passage] if passage else [question]), reused
    system = MULTI_SYSTEM.format(n=q["variants"])
    text, reused = _ask(repo, generation(config, TRANSFORM_MAX_TOKENS), system, question, "multi_query")
    found = [question]
    for variant in variants(text):
        if len(found) > q["variants"]:
            break
        if not any(_same(variant, seen) for seen in found):
            found.append(variant)
    return found, reused


def variants(text: str) -> list[str]:
    """The queries in a reply: the JSON list, else one per line."""
    try:
        listed = json_object(text).get("queries")
        if isinstance(listed, list):
            return [" ".join(str(v).split()) for v in listed if str(v).strip()]
    except ValueError:
        pass
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"') for line in text.splitlines()]
    return [line for line in lines if line and not line.startswith(("{", "}", "```"))]


def passage_chars(config: dict, count: int) -> int:
    """How much of each candidate a rerank prompt shows, so that all of them fit the context window."""
    room = rerank_num_ctx(config) - RERANK_OVERHEAD_TOKENS - RERANK_MAX_TOKENS
    return max(80, min(RERANK_PASSAGE_CHARS, int(room * CHARS_PER_TOKEN / max(1, count))))


def rerank(repo, config: dict, question: str, texts: list[str], k: int) -> tuple[list[int], bool]:
    """(positions into `texts`, most useful first, all of them; reused). The model's order comes
    first; anything it left out follows in retrieval order. Raises LlmError, or ValueError when
    the reply names no passage."""
    limit = passage_chars(config, len(texts))
    blocks = [f"[{n}] {' '.join(body.split())[:limit]}" for n, body in enumerate(texts, 1)]
    user = f"Question: {question.strip()}\n\nPassages:\n\n" + "\n\n".join(blocks)
    text, reused = _ask(repo, generation(config, RERANK_MAX_TOKENS, rerank_num_ctx(config)),
                        RERANK_SYSTEM.format(k=min(k, len(texts))), user, "rerank")
    order = []
    for number in _numbers(text):
        if 1 <= number <= len(texts) and number - 1 not in order:
            order.append(number - 1)
    if not order:
        raise ValueError("no passage named")
    return order + [i for i in range(len(texts)) if i not in order], reused


def _numbers(text: str) -> list[int]:
    try:
        listed = json_object(text).get("order")
        if isinstance(listed, list):
            return [int(v) for v in listed if isinstance(v, (int, float, str)) and str(v).strip().isdigit()]
    except ValueError:
        pass
    return [int(n) for n in re.findall(r"\d+", text)]


def calls(config: dict) -> list[tuple[str, int, int, int]]:
    """The model calls one question makes at query time: [(purpose, input tokens, typical output, max output)]."""
    found = []
    q, r = config["query"], config["rerank"]
    backend = config["generation"]["backend"]
    if q["transform"] == "multi":
        found.append(("multi_query", 250, 40 * q["variants"], output_room(backend, TRANSFORM_MAX_TOKENS)))
    elif q["transform"] == "hyde":
        found.append(("hyde", 200, 150, output_room(backend, TRANSFORM_MAX_TOKENS)))
    if r["method"] == "llm":
        shown = passage_chars(config, r["candidates"]) * r["candidates"] / CHARS_PER_TOKEN
        found.append(("rerank", round(RERANK_OVERHEAD_TOKENS + shown), 60, output_room(backend, RERANK_MAX_TOKENS)))
    return found
