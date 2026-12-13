"""Ask mode: questions across the library in a conversation.

Condense → (route) → retrieve → context → answer, streamed. A follow-up is first
rewritten into a question that stands alone, because retrieval sees one question
and nothing else; the answer model sees that question and the numbered sources.
PDF, page and passage of every citation come from the sources' raw spans, never
from the model, and everything is stored with the message so a
conversation reopens exactly as it was, without asking anything again.
"""

import hashlib
import json
import re
import time

from . import answer, library, pipeline, playground, pricing
from .llm import HELPER_EFFORT, Generation, LlmError, complete, output_room
from .llm import claude_api
from .llm import ollama as ollama_llm

CONDENSE_SYSTEM = """You rewrite the last question of a conversation so it can be understood on its own.

A follow-up often leans on the conversation: it uses "it", "they", "that one", "ten", "to",
or leaves its subject out altogether ("And in children?", "A jak se zapisuje formálně?").
Name what it is about, taken from the conversation. Keep the language and the wording of the
question otherwise. A question on a new topic already stands alone: return it unchanged.
Reply with the rewritten question only: no quotes, no explanation.

Examples:
USER: What does the glutamate hypothesis of schizophrenia propose?
Last question: Which drugs support it?
→ Which drugs support the glutamate hypothesis of schizophrenia?

USER: Co je Moorův automat?
Last question: A jak se zapisuje formálně?
→ Jak se formálně zapisuje Moorův automat?

USER: Co je Moorův automat?
Last question: Čím se liší od Mealyho?
→ Čím se liší Moorův automat od Mealyho automatu?

USER: What is BDNF?
Last question: What is a Turing machine?
→ What is a Turing machine?"""

CONDENSE_USER = "Conversation:\n\n{history}\n\nLast question: {question}"
ANSWER_CHARS_IN_HISTORY = 1200
CONDENSE_MAX_TOKENS = 200
CONDENSE_NUM_CTX = 8192
CLOSEST = 3


def title_of(question: str) -> str:
    """A conversation's first title: its first question on one line, shortened."""
    line = " ".join(question.split())
    return line if len(line) <= 80 else line[:79].rstrip() + "…"


def history(messages: list[dict], turns: int) -> list[tuple[str, str]]:
    """The last `turns` question/answer pairs that got an answer (failed and stopped ones are left out)."""
    pairs = []
    for question, reply in zip(messages, messages[1:]):
        if question["role"] == "user" and reply["role"] == "assistant" and reply["status"] in ("done", "not_found"):
            pairs.append((question["text"], reply["text"]))
    return pairs[-turns:] if turns else []


def condense_prompt(pairs: list[tuple[str, str]], question: str) -> tuple[str, list[dict]]:
    """The rewrite prompt. The oldest turns are left out until it fits CONDENSE_NUM_CTX (by the
    estimate Ollama's fit check uses), so a long history cannot make every follow-up fail."""
    turns = []
    for asked, said in pairs:
        said = answer.strip_citations(said) or "(not found)"
        if len(said) > ANSWER_CHARS_IN_HISTORY:
            said = said[:ANSWER_CHARS_IN_HISTORY].rstrip() + " …"
        turns.append(f"USER: {asked}\nASSISTANT: {said}")
    while True:
        messages = [{"role": "user", "content": CONDENSE_USER.format(history="\n".join(turns), question=question.strip())}]
        fits = ollama_llm.estimate_prompt_tokens(CONDENSE_SYSTEM, messages) + CONDENSE_MAX_TOKENS <= CONDENSE_NUM_CTX
        if fits or len(turns) <= 1:
            return CONDENSE_SYSTEM, messages
        turns.pop(0)


def clean_condensed(text: str, fallback: str) -> str:
    """The first line of the reply without quotes or a 'Question:' label; the question itself if empty."""
    line = next((l.strip() for l in text.strip().splitlines() if l.strip()), "")
    line = re.sub(r"^(rewritten question|question|otázka)\s*:\s*", "", line, flags=re.IGNORECASE)
    line = line.strip().strip('"“”„\'').strip()
    return line or fallback


def same_words(a: str, b: str) -> bool:
    """Whether two questions differ only in case, punctuation and spacing."""
    return re.findall(r"\w+", a.casefold()) == re.findall(r"\w+", b.casefold())


def condenses(config: dict) -> bool:
    """Whether a follow-up is rewritten before it is searched: not with no history to rewrite it with."""
    return config["conversation"]["history_turns"] > 0


def condense_generation(settings: dict, config: dict) -> Generation:
    """The condense slot, else the conversation's answer model; short and deterministic."""
    slot = settings.get("models.condense") or {"backend": config["generation"]["backend"],
                                                "model": config["generation"]["model"]}
    return Generation(backend=slot["backend"], model=slot["model"],
                      max_tokens=output_room(slot["backend"], CONDENSE_MAX_TOKENS), effort=HELPER_EFFORT,
                      num_ctx=CONDENSE_NUM_CTX, temperature=0.0 if slot["backend"] == "ollama" else None)


def _rewrite_key(generation: Generation, pairs: list[tuple[str, str]], question: str) -> tuple[str, str]:
    system, messages = condense_prompt(pairs, question)
    digest = hashlib.sha256(json.dumps([system, messages], ensure_ascii=False).encode()).hexdigest()
    return f"{generation.backend}:{generation.model}", digest


def rewrite_cached(repo, generation: Generation, pairs: list[tuple[str, str]], question: str) -> bool:
    return repo.rewrite(*_rewrite_key(generation, pairs, question)) is not None


def rewrite(repo, generation: Generation, pairs: list[tuple[str, str]], question: str) -> str:
    """A scripted follow-up (eval questions) as it stands alone, asked once per rewriting model:
    the rewrite does not depend on retrieval settings, so a sweep reuses it in every run."""
    key = _rewrite_key(generation, pairs, question)
    cached = repo.rewrite(*key)
    if cached is not None:
        return cached
    system, messages = condense_prompt(pairs, question)
    reply = complete(repo, generation, system, messages, purpose="condense")
    standalone = clean_condensed(reply.text, question)
    if same_words(standalone, question):
        standalone = question
    repo.store_rewrite(*key, standalone)
    return standalone


def estimate(repo, conversation: dict, question: str) -> dict:
    """What asking would cost: the answer (as the Playground estimates it) plus condensing a follow-up."""
    config = pipeline.normalize(conversation["config"])
    found = playground.estimate(repo, config, question, conversation["doc_ids"])
    pairs = history(repo.messages(conversation["id"]), config["conversation"]["history_turns"])
    condense = condense_generation(repo.settings(), config) if pairs else None
    found["condense"] = None
    if condense:
        system, messages = condense_prompt(pairs, question)
        paid = condense.backend == "api"
        if paid:
            try:
                tokens = claude_api.count_prompt(repo, condense.model, system, messages)
            except LlmError as error:
                raise playground.PipelineError(f"llm.{error.code}", **error.params) from error
        else:
            tokens = ollama_llm.estimate_prompt_tokens(system, messages)
        found["condense"] = {"backend": condense.backend, "model": condense.model, "input_tokens": tokens, "paid": paid,
                             "cost_max_usd": pricing.cost(condense.model, tokens, condense.max_tokens) if paid else 0.0}
        if paid:
            found["paid"] = True
            found["cost_input_usd"] += pricing.cost(condense.model, tokens)
            found["cost_max_usd"] += found["condense"]["cost_max_usd"]
    return found


def needs_confirmation(repo, conversation: dict) -> bool:
    """Whether asking may spend money: a Claude API answer model, or API condensing of a follow-up."""
    config = pipeline.normalize(conversation["config"])
    if config["generation"]["backend"] == "api":
        return True
    if conversation["messages"] and config["conversation"]["history_turns"]:
        return condense_generation(repo.settings(), config).backend == "api"
    return False


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _passage(chunk: dict, pages) -> dict:
    return {"doc_id": chunk["doc_id"], "filename": chunk["filename"], "page": chunk["page"],
            "page_end": library.page_range(pages(chunk["doc_id"]), chunk["raw_start"], chunk["raw_end"])[1],
            "raw_start": chunk["raw_start"], "raw_end": chunk["raw_end"], "heading": chunk.get("heading"),
            "body": chunk["body"]}


def ask(repo, conversation: dict, question: str, emit, stopped) -> dict:
    """Answers `question` in `conversation` and stores both messages; returns the assistant message.

    `emit(event)` receives progress as it happens: {"type": "condensed" | "sources" | "delta", ...}.
    `stopped()` is polled while the answer streams; once it returns True the answer ends there.
    A failure is stored as a failed message (with its error code) rather than raised.
    """
    started_all = time.perf_counter()
    config = pipeline.normalize(conversation["config"])
    doc_ids = conversation["doc_ids"]
    pairs = history(repo.messages(conversation["id"]), config["conversation"]["history_turns"])
    repo.add_message(conversation["id"], "user", question)
    if conversation["messages"] == 0:
        repo.update_conversation(conversation["id"], title=title_of(question))

    stages: list[dict] = []
    costs = {"cost_usd": 0.0, "api_equiv_usd": 0.0}
    standalone = question
    page_lists: dict[int, list[dict]] = {}

    def pages(doc_id: int) -> list[dict]:
        if doc_id not in page_lists:
            page_lists[doc_id] = repo.document_pages(doc_id)
        return page_lists[doc_id]

    def store(status: str, text: str = "", **fields) -> dict:
        meta = {"stages": stages, "ms": _ms(started_all), **costs, **fields.pop("meta", {})}
        message_id = repo.add_message(conversation["id"], "assistant", text, status=status,
                                      standalone=standalone if standalone != question else None, meta=meta, **fields)
        return next(m for m in repo.messages(conversation["id"]) if m["id"] == message_id)

    calling = "condense"          # the model call an LlmError comes from
    try:
        if pairs:
            started = time.perf_counter()
            generation = condense_generation(repo.settings(), config)
            system, messages = condense_prompt(pairs, question)
            reply = complete(repo, generation, system, messages, purpose="condense")
            standalone = clean_condensed(reply.text, question)
            if same_words(standalone, question):     # nothing was rewritten ("?" added): not shown as a rewrite
                standalone = question
            costs["cost_usd"] += reply.cost_usd
            costs["api_equiv_usd"] += reply.api_equiv_usd
            stages.append({"stage": "condense", "status": "done", "ms": _ms(started), "model": reply.model,
                           "tokens_in": reply.input_tokens, "tokens_out": reply.output_tokens})
            emit({"type": "condensed", "question": standalone})
        else:
            stages.append({"stage": "condense", "status": "skipped"})

        space = playground.space(repo, config, doc_ids)
        ranked = playground.search(repo, config, space, standalone, stages)
        started = time.perf_counter()
        sources, context_text = playground.sources_of(config, space, ranked)
        stages.append({"stage": "context", "status": "done", "ms": _ms(started), "sources": len(sources),
                       "tokens": sum(round(len(s["body"]) * s["tokens_per_char"]) for s in sources)})
        shown = [{"n": s["n"], **_passage(s, pages)} for s in sources]
        closest = [_passage(space["chunks"][row["index"]], pages) for row in ranked if not row["used"]][:CLOSEST]
        emit({"type": "sources", "sources": shown})
        if not sources:
            stages.append({"stage": "answer", "status": "skipped"})
            return store("not_found", sources=[], closest=closest, citations=[])

        system = answer.system_prompt(config["generation"]["strict"])
        user = answer.user_prompt(context_text, standalone)

        def on_text(piece: str) -> bool:
            emit({"type": "delta", "text": piece})
            return not stopped()

        calling = "answer"
        reply = complete(repo, playground.generation(config), system, [{"role": "user", "content": user}],
                         purpose="answer", on_text=on_text)
    except LlmError as error:
        # Query transform and rerank failures arrive as PipelineError; this is condensing or answering.
        stages.append({"stage": calling, "status": "failed"})
        return store("failed", error_code=f"llm.{error.code}", meta={"params": error.params})
    except playground.PipelineError as error:
        return store("failed", error_code=error.code, meta={"params": error.params})

    costs["cost_usd"] += reply.cost_usd
    costs["api_equiv_usd"] += reply.api_equiv_usd
    stages.append({"stage": "answer", "status": "done", "ms": reply.latency_ms, "model": reply.model,
                   "backend": reply.backend, "tokens_in": reply.input_tokens + reply.cache_read_tokens + reply.cache_write_tokens,
                   "tokens_out": reply.output_tokens, "warnings": reply.warnings})
    read = answer.read(reply.text, sources)
    playground.place_citations(repo, read, pages)
    if reply.stop_reason == "stopped":
        status = "stopped"
    else:
        status = "not_found" if read["not_found"] else "done"
    text = "" if status == "not_found" else read["text"]
    return store(status, text, sources=shown, closest=closest, citations=read["citations"],
                 meta={"model": reply.model, "backend": reply.backend, "unknown": read["unknown"],
                       "tokens_in": stages[-1]["tokens_in"], "tokens_out": reply.output_tokens})
