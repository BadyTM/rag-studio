"""Answering eval questions and grading the answers with a judge model.

The run's answer model answers from the sources retrieval found, exactly as in
the Playground. The judge then reads the question, the reference answer, the
sources and the answer, and returns structured verdicts, never a score: the
app counts the verdicts into metrics, so a metric always means the same thing.

Per question (None where it does not apply):
- faithfulness  share of the answer's claims the sources support
- correctness   the answer against the reference: correct 1 · partial 0.5 · wrong 0
- relevance     whether it answers what was asked: full 1 · partial 0.5 · none 0
- citations     share of (cited source, citing sentences) pairs where the source says it;
                a number that names no source counts as wrong
- refusal       unanswerable questions only: 1 when the answer says it is not in the library

The app decides which citations exist (answer.cited_numbers); the judge only
says whether each holds. A refusal needs no judge, and nor does an answerable
question refused (correctness and relevance 0, nothing to check for the rest).
"""

import logging

from .. import answer, chat, playground, pricing, techniques
from ..llm import Generation, LlmError, complete, json_object, output_room

log = logging.getLogger(__name__)

METRICS = ("faithfulness", "correctness", "relevance", "citations", "refusal")
GRADES = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}
RELEVANCE = {"full": 1.0, "partial": 0.5, "none": 0.0}
MAX_TOKENS = 2048
OLLAMA_NUM_CTX = 16384
ANSWER_KEEP_CHARS = 4000     # of each answer, kept with the run's results for reading back

SYSTEM = """You grade an answer a search assistant wrote from numbered sources. You check the answer; you do not answer the question yourself.

You get the question, a reference answer written by whoever made the test (it may be missing), the numbered sources the assistant was given, the assistant's answer, and the citations to check: each is a source number with the sentences of the answer that cite it.

- claims: split the answer into its factual claims, one fact each, in the answer's own words. A claim is supported only when the sources state it or it follows directly from them. What you know that the sources do not say does not count.
- citations: for each citation id, supports is true when that source says what the citing sentences claim.
- correctness: compare the answer with the reference answer. "correct": the same facts and nothing that contradicts them; "partial": part of them, or with an error; "wrong": misses or contradicts them. "none" when there is no reference answer.
- relevance: "full" when the answer addresses what was asked, "partial" when only part of it or mostly something else, "none" when it does not.
Question, answer and sources may be in different languages: judge the meaning, not the wording.

Reply with JSON only:
{"claims": [{"claim": "...", "supported": true}], "citations": [{"id": "C1", "supports": true}], "correctness": "correct", "relevance": "full", "note": "the main problem in one sentence, or empty"}"""

USER = """Question: {question}

Reference answer: {reference}

Sources:

{context}

Answer:
{answer}

Citations to check:
{citations}"""

RETRY = "That reply could not be read as JSON ({error}). Reply again with the same grades as one JSON object only."


class JudgeError(Exception):
    def __init__(self, code: str, **params):
        super().__init__(code)
        self.code = code
        self.params = params


def generation(judge: dict) -> Generation:
    ollama = judge["backend"] == "ollama"
    return Generation(backend=judge["backend"], model=judge["model"], max_tokens=output_room(judge["backend"], MAX_TOKENS),
                      num_ctx=OLLAMA_NUM_CTX, temperature=0.0 if ollama else None)


def citation_checks(text: str, sources: list[dict]) -> tuple[list[dict], int]:
    """The citations to ask about, [{id, n, sentences}], and how many numbers name no source."""
    known = {s["n"] for s in sources}
    numbers = answer.cited_numbers(text)
    checks = [{"id": f"C{i}", "n": n, "sentences": answer.cited_text(text, n)}
              for i, n in enumerate([n for n in numbers if n in known], 1)]
    return checks, sum(1 for n in numbers if n not in known)


def prompt(question: str, reference: str, context: str, text: str, checks: list[dict]) -> tuple[str, list[dict]]:
    lines = "\n".join(f'{c["id"]} [{c["n"]}]: "{c["sentences"]}"' for c in checks) or "none"
    user = USER.format(question=question, reference=reference.strip() or "(none)", context=context,
                       answer=text.strip(), citations=lines)
    return SYSTEM, [{"role": "user", "content": user}]


def _flag(value) -> bool | None:
    return value if isinstance(value, bool) else None


def scores(verdict: dict, checks: list[dict], unknown: int, has_reference: bool) -> dict:
    """The metrics a judge's verdict counts up to. Raises ValueError on a verdict not shaped as asked."""
    claims = verdict.get("claims")
    if not isinstance(claims, list):
        raise ValueError("claims is not a list")
    supported = [_flag(c.get("supported")) for c in claims if isinstance(c, dict)]
    if any(s is None for s in supported):
        raise ValueError("a claim without supported true/false")
    given = {c.get("id"): _flag(c.get("supports")) for c in verdict.get("citations") or [] if isinstance(c, dict)}
    held = [given.get(c["id"]) for c in checks]
    if any(h is None for h in held):
        raise ValueError("a citation left ungraded")
    correctness = verdict.get("correctness")
    relevance = verdict.get("relevance")
    if relevance not in RELEVANCE or (has_reference and correctness not in GRADES):
        raise ValueError("correctness or relevance is not one of the given words")
    cited = len(held) + unknown
    return {
        "faithfulness": sum(supported) / len(supported) if supported else None,
        "correctness": GRADES[correctness] if has_reference else None,
        "relevance": RELEVANCE[relevance],
        "citations": sum(held) / cited if cited else None,
    }


# Estimate ------------------------------------------------------------------

ANSWER_PROMPT_TOKENS = 250     # answer instructions and question around the context
JUDGE_PROMPT_TOKENS = 700      # judge instructions, reference answer, citation list
ANSWER_OUTPUT_TOKENS = 250
VERDICT_OUTPUT_TOKENS = 400
REWRITE_TOKENS = (500, 30)     # in, out
# Seconds per call until this machine has measured that model.
DEFAULT_SECONDS = {"ollama": 15.0, "cli": 10.0, "api": 4.0}


def seconds_per_call(repo, backend: str, model: str) -> float:
    """The mean time of a model's calls on this machine, once it has made three; a default until then."""
    calls, ms = repo.call_latency(model)
    return ms / calls / 1000 if calls >= 3 else DEFAULT_SECONDS.get(backend, 10.0)


def context_tokens(config: dict) -> int:
    """About how many context tokens a configuration hands the answer model."""
    chunking = config["chunking"]
    size = chunking["size"] if chunking["unit"] == "tokens" else chunking["size"] / 4
    expanded = 1 + 2 * config["context"]["neighbors"]          # parent expansion brings neighbours
    return round(min(config["context"]["max_tokens"], config["retrieval"]["top_k"] * size * expanded))


def plan(repo, configs: list[dict], questions: list[dict], judge: dict | None, settings: dict | None = None) -> dict:
    """The model calls scoring `questions` under each of `configs` takes: follow-up rewrites (cached
    ones skipped), query transforms and reranks, answers and verdicts (with a judge), their tokens,
    cost and time. `settings` pick the rewriter (an experiment's own); the stored ones by default."""
    settings = settings or repo.settings()
    calls: dict[tuple[str, str], dict] = {}      # (backend, model) -> {calls, in, out, max_out}

    def add(backend: str, model: str, count: int, tokens_in: int, tokens_out: int, max_out: int) -> None:
        if count:
            entry = calls.setdefault((backend, model), {"calls": 0, "in": 0, "out": 0, "max_out": 0})
            entry["calls"] += count
            entry["in"] += count * tokens_in
            entry["out"] += count * tokens_out
            entry["max_out"] += count * max_out

    rewrites, seen = 0, set()
    for config in configs:
        if not chat.condenses(config):
            continue
        rewriter = chat.condense_generation(settings, config)
        for q in questions:
            if q["kind"] != "follow_up" or not q.get("previous"):
                continue
            pairs = [(q["previous"]["question"], q["previous"].get("answer") or "")]
            key = (rewriter.backend, rewriter.model, q["id"])
            if key not in seen and not chat.rewrite_cached(repo, rewriter, pairs, q["question"]):
                rewrites += 1
                add(rewriter.backend, rewriter.model, 1, *REWRITE_TOKENS, rewriter.max_tokens)
            seen.add(key)
    # Query-time techniques: a transform depends only on the question, so runs share it.
    helpers, transformed = 0, set()
    for config in configs:
        g = config["generation"]
        for purpose, tokens_in, tokens_out, max_out in techniques.calls(config):
            for q in questions:
                key = (g["backend"], g["model"], purpose, config["query"]["variants"], q["id"])
                if purpose != "rerank" and key in transformed:
                    continue
                transformed.add(key)
                helpers += 1
                add(g["backend"], g["model"], 1, tokens_in, tokens_out, max_out)
    answers = judgments = 0
    if judge:
        for config in configs:
            g, context = config["generation"], context_tokens(config)
            graded = sum(1 for q in questions if q["kind"] != "unanswerable")
            answers += len(questions)
            judgments += graded
            add(g["backend"], g["model"], len(questions), context + ANSWER_PROMPT_TOKENS, ANSWER_OUTPUT_TOKENS,
                g["max_tokens"])
            add(judge["backend"], judge["model"], graded, context + ANSWER_OUTPUT_TOKENS + JUDGE_PROMPT_TOKENS,
                VERDICT_OUTPUT_TOKENS, generation(judge).max_tokens)
    paid = [(model, e) for (backend, model), e in calls.items() if backend == "api"]
    return {"rewrites": rewrites, "helpers": helpers, "answers": answers, "judgments": judgments,
            "models": [{"backend": b, "model": m, "calls": e["calls"]} for (b, m), e in calls.items()],
            "paid": bool(paid), "priced": all(pricing.known(m) for m, _ in paid),
            "subscription": any(backend == "cli" for backend, _ in calls),
            "cost_usd": sum(pricing.cost(m, e["in"], e["out"]) for m, e in paid),
            "cost_max_usd": sum(pricing.cost(m, e["in"], e["max_out"]) for m, e in paid),
            "seconds": sum(e["calls"] * seconds_per_call(repo, b, m) for (b, m), e in calls.items())}


def _stats(reply) -> dict:
    return {"input_tokens": reply.input_tokens + reply.cache_read_tokens + reply.cache_write_tokens,
            "output_tokens": reply.output_tokens, "cost_usd": reply.cost_usd, "api_equiv_usd": reply.api_equiv_usd,
            "ms": reply.latency_ms}


def evaluate(repo, config: dict, space: dict, ranked: list[dict], question: dict, asked: str, judge: dict) -> dict:
    """Answers `asked` (the question, or a follow-up as it stands alone) from what retrieval ranked,
    and has `judge` grade the answer. Raises JudgeError when a model call fails."""
    sources, context = playground.sources_of(config, space, ranked)
    empty = {name: None for name in METRICS}
    unanswerable = question["kind"] == "unanswerable"
    if not sources:
        read, answered = {"text": "", "not_found": True}, None
    else:
        system = answer.system_prompt(config["generation"]["strict"])
        try:
            reply = complete(repo, playground.generation(config), system,
                             [{"role": "user", "content": answer.user_prompt(context, asked)}], purpose="eval_answer")
        except LlmError as error:
            raise JudgeError(f"llm.{error.code}", **error.params) from error
        read, answered = answer.read(reply.text, sources), _stats(reply)
    found = {"answer": read["text"][:ANSWER_KEEP_CHARS], "not_found": read["not_found"], "answer_usage": answered,
             "judge_usage": None, "verdict": None}
    if unanswerable:
        return {**found, **empty, "refusal": 1.0 if read["not_found"] else 0.0}
    if read["not_found"]:
        return {**found, **empty, "correctness": 0.0 if question["answer"] else None, "relevance": 0.0}

    checks, unknown = citation_checks(read["text"], sources)
    system, messages = prompt(asked, question["answer"], context, read["text"], checks)
    for attempt in (1, 2):      # an unreadable verdict goes back once, saying what was wrong
        try:
            reply = complete(repo, generation(judge), system, messages, purpose="judge")
        except LlmError as error:
            raise JudgeError(f"llm.{error.code}", **error.params) from error
        try:
            verdict = json_object(reply.text)
            graded = scores(verdict, checks, unknown, bool(question["answer"]))
            break
        except ValueError as error:
            log.warning("judge reply is unreadable (%s), attempt %d: %.2000r", error, attempt, reply.text)
            messages = [*messages, {"role": "assistant", "content": reply.text},
                        {"role": "user", "content": RETRY.format(error=error)}]
    else:
        raise JudgeError("judge_bad_json")
    given = {v.get("id"): v.get("supports") for v in verdict.get("citations") or [] if isinstance(v, dict)}
    kept = {"claims": [{"claim": str(c.get("claim", ""))[:300], "supported": c.get("supported")}
                       for c in verdict["claims"] if isinstance(c, dict)],
            "citations": [{"n": c["n"], "sentences": c["sentences"][:300], "supports": given[c["id"]]} for c in checks],
            "unknown_citations": unknown, "correctness": verdict.get("correctness"),
            "relevance": verdict.get("relevance"), "note": str(verdict.get("note") or "")[:500]}
    return {**found, **empty, **graded, "judge_usage": _stats(reply), "verdict": kept}
