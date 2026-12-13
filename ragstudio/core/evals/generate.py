"""Generating questions from document sections.

The generator model reads one section (two for a multi-hop question) and
writes questions of one kind as JSON, each with verbatim evidence quotes. Every
quote is looked up in the raw text (validate.py); a question with a quote that
is not there is stored as rejected. The model never says where a quote is: the
app finds it.

One task = one model call = one job item, so a long generation shows progress
and a failed call loses only its own questions.
"""

import logging
import math
import random
from pathlib import Path

from .. import chunking, library, pricing, tokens
from ..llm import Generation, LlmError, complete, json_object, output_room
from ..retrieve.bm25 import tokenize
from . import KINDS, place, split_of

log = logging.getLogger(__name__)

SECTION_CHARS = 6000     # about one page and a half: enough context, a cheap call
MIN_SECTION_CHARS = 400
OUTPUT_PER_QUESTION = 250
MAX_TOKENS = 4096
OLLAMA_NUM_CTX = 12288
PARTNER_STEM = 5         # letters kept per word when comparing sections' vocabulary

LANGUAGES = ("document", "en", "cs")
LANGUAGE_NAMES = {"en": "English", "cs": "Czech"}

SYSTEM = """You write test questions for evaluating a search system over a library of documents (study notes, \
lecture slides, papers). Each question comes with a reference answer and evidence: passages copied from the \
sources that support the answer.

Rules for evidence:
- Copy every quote character for character from the source. Do not fix typos, reorder, translate, shorten \
with "..." or join passages that are apart. A quote that cannot be found word for word makes the question \
invalid.
- A quote is one to three consecutive sentences (or table/list lines) that contain the answer.
- `source` is the letter of the source the quote is from.

Rules for questions:
- Ask about the subject, the way a student would. Never refer to "the text", "the document", "the source", \
"the slide" or "the section".
- Each question must make sense on its own, unless it is a follow-up.
- Prefer questions whose answers matter for understanding the topic over trivia like page numbers.
- {language}

Reply with JSON only, no other text:
{{"questions": [{{"question": "...", "answer": "...", "evidence": [{{"source": "A", "quote": "..."}}]{previous}}}]}}"""

KIND_TASKS = {
    "factual": "Write {n} factual question(s). Each answer is stated in one place of source A; give one quote "
               "from A that contains it.",
    "multi_hop": "Write {n} question(s) that need facts from both sources to answer: something from A combined "
                 "with something from B (a comparison, a cause and its effect, two parts of one process). Give "
                 "two quotes, one from A and one from B.",
    "unanswerable": "Write {n} question(s) on the topic of source A that a reader would plausibly ask but that "
                    "source A does not answer (a related detail it never states). Use \"evidence\": [] and "
                    "\"answer\": \"\".",
    "follow_up": "Write {n} two-turn conversation(s). \"previous\" is a first question with its answer, both "
                 "about source A. \"question\" is a follow-up that only makes sense after it (it uses \"it\", "
                 "\"they\", \"and what about...\"), and its answer is in source A; give one quote from A for "
                 "the follow-up.",
}

USER = "{task}\n\n{sources}"

RETRY = ("That reply could not be read as JSON ({error}). Reply again with the same questions as one JSON object "
         "only, writing line breaks inside strings as \\n.")


def sections(repo, document: dict) -> list[dict]:
    """A document cut into sections of about SECTION_CHARS at headings and paragraphs."""
    derived = library.view(repo, document["id"], "clean", {"headers": True, "dehyphenate": True, "whitespace": True})
    params = chunking.Params(strategy="heading", size=SECTION_CHARS, overlap=0, min_size=SECTION_CHARS // 4,
                             unit="chars")
    found, _ = chunking.chunk(derived.text, params, 1.0)
    # Short pieces (a title page, a lone heading) give poor questions; a short document is one section.
    kept = [p for p in found if p.end - p.start >= MIN_SECTION_CHARS]
    if not kept and derived.text.strip():
        kept = [chunking.Chunk(0, len(derived.text), found[0].heading if found else None)]
    return [{"doc_id": document["id"], "filename": document["filename"], "heading": piece.heading,
             "text": derived.text[piece.start:piece.end], "language": document["language"],
             "title": document["title"] or Path(document["filename"]).stem} for piece in kept]


def _spread(items: list, count: int, rng: random.Random) -> list:
    """`count` items spread evenly over the list from a random start (wrapping, so count may exceed it)."""
    if not items:
        return []
    step = len(items) / max(count, 1)
    offset = rng.random() * step
    return [items[int(offset + n * step) % len(items)] for n in range(count)]


def plan(repo, doc_ids: list[int], counts: dict[str, int], per_section: int, seed: int = 0) -> list[dict]:
    """The model calls a generation makes: [{kind, n, sections}]."""
    rng = random.Random(seed)
    documents = [d for d in repo.documents() if d["id"] in set(doc_ids)]
    pool = [s for d in sorted(documents, key=lambda d: d["id"]) for s in sections(repo, d)]
    tasks = []
    for kind in KINDS:
        wanted = counts.get(kind, 0)
        calls = math.ceil(wanted / per_section) if wanted else 0
        sizes = [per_section] * (wanted // per_section) + ([wanted % per_section] if wanted % per_section else [])
        for n, section in zip(sizes, _spread(pool, calls, rng)):
            chosen = [section]
            if kind == "multi_hop":
                partner = _partner(pool, section, rng)
                if partner is None:
                    continue
                chosen.append(partner)
            tasks.append({"kind": kind, "n": n, "sections": chosen})
    return tasks


def _partner(pool: list[dict], section: dict, rng: random.Random) -> dict | None:
    """A second section for a multi-hop question: the one sharing the most vocabulary with it.

    Two unrelated sections (automata and neurology) give the model nothing to
    connect, so it writes no question at all. Neighbouring sections of the same
    document are skipped: they are one passage cut in two, not two hops.
    """
    index = next(i for i, s in enumerate(pool) if s is section)
    words = set(tokenize(section["text"], True, PARTNER_STEM))
    best, best_score = None, 0.0
    for i, other in enumerate(pool):
        if other["doc_id"] == section["doc_id"] and abs(i - index) <= 1:
            continue
        theirs = set(tokenize(other["text"], True, PARTNER_STEM))
        score = len(words & theirs) / (len(words | theirs) or 1) + rng.random() * 1e-6
        if score > best_score:
            best, best_score = other, score
    return best


def _language_rule(language: str) -> str:
    if language in LANGUAGE_NAMES:
        name = LANGUAGE_NAMES[language]
        return (f"Write questions and answers in {name}, even when a source is in another language. "
                f"Quotes stay exactly as they are in the source.")
    return "Write questions and answers in the language of the source they are about."


def prompts(task: dict, language: str) -> tuple[str, str]:
    """(system, user) for one task."""
    previous = ', "previous": {"question": "...", "answer": "..."}' if task["kind"] == "follow_up" else ""
    system = SYSTEM.format(language=_language_rule(language), previous=previous)
    blocks = []
    for letter, section in zip("AB", task["sections"]):
        head = f"[{letter}] {section['title']}"
        if section["heading"]:
            head += f" — {section['heading']}"
        blocks.append(f"{head}\n{section['text']}")
    return system, USER.format(task=KIND_TASKS[task["kind"]].format(n=task["n"]), sources="\n\n".join(blocks))


def generation(generator: dict) -> Generation:
    ollama = generator["backend"] == "ollama"
    return Generation(backend=generator["backend"], model=generator["model"],
                      max_tokens=output_room(generator["backend"], MAX_TOKENS),
                      num_ctx=OLLAMA_NUM_CTX, temperature=0.7 if ollama else None)


def estimate(repo, tasks: list[dict], generator: dict, language: str) -> dict:
    """Tokens and dollars a generation will take, from chars/token ratios (no model asked)."""
    ratios = {}
    input_tokens = output_tokens = 0
    for task in tasks:
        system, user = prompts(task, language)
        doc = task["sections"][0]["doc_id"]
        if doc not in ratios:
            ratios[doc] = tokens.ratio(repo, repo.document(doc))["chars_per_token"]
        input_tokens += tokens.estimate(len(system) + len(user), ratios[doc])
        output_tokens += task["n"] * OUTPUT_PER_QUESTION
    paid = generator["backend"] == "api"
    max_output = len(tasks) * generation(generator).max_tokens
    model = generator["model"]
    return {"backend": generator["backend"], "model": model, "calls": len(tasks),
            "questions": sum(t["n"] for t in tasks), "input_tokens": input_tokens, "output_tokens": output_tokens,
            "max_output_tokens": max_output, "paid": paid, "priced": pricing.known(model),
            "cost_usd": pricing.cost(model, input_tokens, output_tokens),
            "cost_max_usd": pricing.cost(model, input_tokens, max_output)}


def parse(text: str) -> list[dict]:
    """The questions in a generator reply. Raises ValueError when it is not the JSON asked for."""
    questions = json_object(text).get("questions")
    if not isinstance(questions, list):
        raise ValueError("no questions list")
    return [q for q in questions if isinstance(q, dict)]


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def check(repo, task: dict, item: dict, pages: dict[int, list[dict]]) -> dict:
    """One generated question, with its evidence placed, as a row; `status` says whether it validated."""
    kind = task["kind"]
    row = {"kind": kind, "question": _text(item.get("question")), "answer": _text(item.get("answer")),
           "previous": None, "evidence": [], "status": "validated", "reject_code": None}
    if kind == "follow_up":
        previous = item.get("previous") if isinstance(item.get("previous"), dict) else {}
        row["previous"] = {"question": _text(previous.get("question")), "answer": _text(previous.get("answer"))}

    def reject(code: str) -> dict:
        return {**row, "status": "rejected", "reject_code": code}

    if not row["question"]:
        return reject("empty_question")
    if kind == "follow_up" and not row["previous"]["question"]:
        return reject("follow_up_needs_previous")
    if kind == "unanswerable":
        return row
    letters = {letter: section for letter, section in zip("AB", task["sections"])}
    raw_evidence = item.get("evidence") if isinstance(item.get("evidence"), list) else []
    used = set()
    for entry in raw_evidence:
        if not isinstance(entry, dict):
            continue
        letter = _text(entry.get("source")).strip("[]").upper()[:1] or "A"
        section = letters.get(letter)
        if section is None:
            row["evidence"].append({"doc_id": task["sections"][0]["doc_id"], "quote": _text(entry.get("quote"))})
            return reject("unknown_source")
        found = place(repo, section["doc_id"], _text(entry.get("quote")), pages[section["doc_id"]])
        row["evidence"].append({k: v for k, v in found.items() if k != "code"})
        if "code" in found:
            return reject(found["code"])
        used.add(letter)
    if not row["evidence"]:
        return reject("evidence_missing")
    if kind == "multi_hop" and len(used) < 2:
        return reject("multi_hop_one_source")
    return row


def run_task(repo, set_id: int, task: dict, generator: dict, language: str) -> dict:
    """One model call: generates, validates and stores a task's questions. A job item."""
    first = task["sections"][0]
    label = first["filename"] + (f" — {first['heading']}" if first["heading"] else "")
    system, user = prompts(task, language)
    messages = [{"role": "user", "content": user}]
    items = None
    for attempt in (1, 2):      # an unreadable reply goes back once, saying what was wrong
        try:
            reply = complete(repo, generation(generator), system, messages, purpose="eval_generate")
        except LlmError as error:
            return {"item": label, "status": "failed", "code": f"llm.{error.code}"}
        try:
            items = parse(reply.text)
            break
        except ValueError as error:
            log.warning("generator reply is not JSON (%s), attempt %d: %.2000r", error, attempt, reply.text)
            messages = [*messages, {"role": "assistant", "content": reply.text},
                        {"role": "user", "content": RETRY.format(error=error)}]
    if items is None:
        return {"item": label, "status": "failed", "code": "generator_bad_json"}
    pages = {s["doc_id"]: repo.document_pages(s["doc_id"]) for s in task["sections"]}
    seen = {q["question"] for q in repo.eval_questions(set_id)}
    rows = []
    for item in items[:task["n"]]:
        row = check(repo, task, item, pages)
        if row["question"] in seen:
            continue
        seen.add(row["question"])
        rows.append({**row, "model": reply.model, "split": split_of(set_id, row["question"])})
    repo.add_eval_questions(set_id, rows)
    validated = sum(1 for r in rows if r["status"] == "validated")
    return {"item": label, "status": "done", "validated": validated, "rejected": len(rows) - validated}
