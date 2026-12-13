"""One question through the whole pipeline, with what each stage took.

Condense → Transform → Embed query → Route → Retrieve → Rerank → Context → Answer.
A stage the configuration leaves off shows as skipped. A run on the Claude API
costs money, so it needs a confirmed estimate first.
"""

import threading
import time
from collections import OrderedDict

import numpy as np

from . import answer, context, index, library, pricing, summaries, techniques, text
from .embed import EmbedError, cache
from .llm import Generation, LlmError, complete
from .llm import claude_api
from .llm import ollama as ollama_llm
from .retrieve.bm25 import Bm25
from .retrieve.search import rank


class PipelineError(Exception):
    def __init__(self, code: str, **params):
        super().__init__(code)
        self.code = code
        self.params = params


class NeedsConfirmation(Exception):
    def __init__(self, estimate: dict):
        super().__init__("confirm_required")
        self.estimate = estimate


# Chunks, vectors and BM25 statistics for recent (chunk set, model, documents),
# so a second question does not reload them. Keyed by the set's build state.
_spaces: OrderedDict = OrderedDict()
_lock = threading.Lock()


def _space(repo, config: dict, set_id: int, doc_ids: list[int] | None, with_vectors: bool) -> dict:
    """Chunks (and their vectors, when the method needs them) for a set and document filter.

    BM25 alone never asks the embedding model anything, so it works with Ollama off.
    """
    built = repo.chunk_set_documents(set_id)
    signature = tuple(sorted((doc, row["built_at"], row["chunk_count"]) for doc, row in built.items()))
    model = cache.model_row(repo, config["embedding"]["model"]) if with_vectors else None
    key = (set_id, model["id"] if model else None, tuple(sorted(doc_ids)) if doc_ids is not None else None, signature)
    with _lock:
        if key in _spaces:
            _spaces.move_to_end(key)
            return _spaces[key]
    chunks = repo.chunks(set_id, doc_ids)
    vectors, missing = None, 0
    if model:
        shas = [cache.sha(model["doc_prefix"] + index.embedded_text(c)) for c in chunks]
        found = repo.cached_vectors(model["id"], shas)
        missing = sum(1 for s in shas if s not in found)
        if chunks and not missing:
            vectors = np.stack([found[s] for s in shas]).astype(np.float32)
    space = {"chunks": chunks, "vectors": vectors, "missing": missing, "bm25": {}}
    if missing:                    # not kept: the vectors may be embedded before the next run
        return space
    with _lock:
        _spaces[key] = space
        while len(_spaces) > 3:
            _spaces.popitem(last=False)
    return space


def _bm25(space: dict, params: dict) -> Bm25:
    key = (params["fold"], params["stem"])
    if key not in space["bm25"]:
        space["bm25"][key] = Bm25([index.embedded_text(c) for c in space["chunks"]], *key)
    return space["bm25"][key]


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def generation(config: dict) -> Generation:
    g = config["generation"]
    return Generation(backend=g["backend"], model=g["model"], max_tokens=g["max_tokens"], effort=g["effort"],
                      num_ctx=g["num_ctx"], temperature=g["temperature"] if g["backend"] == "ollama" else None)


def space(repo, config: dict, doc_ids: list[int] | None) -> dict:
    """What retrieval searches for a configuration and document filter. Raises PipelineError
    when the index for those documents is not built (or, for dense methods, not embedded)."""
    set_id = index.find_chunk_set_id(repo, config)
    stale = index.stale_documents(repo, config, set_id)
    if any(doc_ids is None or d["id"] in doc_ids for d in stale):
        raise PipelineError("index_not_built")
    if set_id is None:
        raise PipelineError("no_chunks")
    try:
        found = _space(repo, config, set_id, doc_ids, with_vectors=config["retrieval"]["method"] != "bm25")
    except EmbedError as error:
        raise PipelineError(f"embed.{error.code}", **error.params) from error
    if not found["chunks"]:
        raise PipelineError("no_chunks")
    if found["missing"]:
        raise PipelineError("index_not_embedded", missing=found["missing"])
    return found


def _model_call(call):
    """Runs a query-time model call; its failure is the pipeline's."""
    try:
        return call()
    except LlmError as error:
        raise PipelineError(f"llm.{error.code}", **error.params) from error


def search(repo, config: dict, space_: dict, question: str, stages: list[dict]) -> list[dict]:
    """Transform, Embed query, Route, Retrieve and Rerank: the ranked candidates (search.rank rows)."""
    retrieval = config["retrieval"]
    top_n = config["routing"]["top_n"]
    started = time.perf_counter()
    if config["query"]["transform"] != "none":
        queries, reused = _model_call(lambda: techniques.queries(repo, config, question))
        stages.append({"stage": "transform", "status": "done", "ms": _ms(started), "model": config["generation"]["model"],
                       "kind": config["query"]["transform"], "queries": queries[1:], "reused": reused})
    else:
        queries = [question]
        stages.append({"stage": "transform", "status": "skipped"})

    query_vectors = [None] * len(queries)
    started = time.perf_counter()
    if retrieval["method"] in ("dense", "hybrid") or top_n:
        try:
            vectors, embedded = cache.embed(repo, config["embedding"]["model"], queries, "query")
        except EmbedError as error:
            raise PipelineError(f"embed.{error.code}", **error.params) from error
        query_vectors = list(vectors)
        stages.append({"stage": "embed", "status": "done", "ms": _ms(started), "model": config["embedding"]["model"],
                       "cached": embedded == 0})
    else:
        stages.append({"stage": "embed", "status": "skipped"})
    query_vector = query_vectors[0]

    subset = None
    doc_ids = sorted({c["doc_id"] for c in space_["chunks"]})
    if top_n and len(doc_ids) > top_n:
        started = time.perf_counter()
        try:
            routed = summaries.route(repo, config["embedding"]["model"], query_vector, doc_ids, top_n)
        except EmbedError as error:
            raise PipelineError(f"embed.{error.code}", **error.params) from error
        if routed["routed"]:
            keep = set(routed["doc_ids"])
            subset = [i for i, c in enumerate(space_["chunks"]) if c["doc_id"] in keep]
        stages.append({"stage": "route", "status": "done" if routed["routed"] else "skipped", "ms": _ms(started),
                       "documents": len(routed["doc_ids"]), "of": len(doc_ids), "missing": len(routed["missing"])})
    else:
        stages.append({"stage": "route", "status": "skipped"})

    started = time.perf_counter()
    bm25 = _bm25(space_, retrieval) if retrieval["method"] in ("bm25", "hybrid") else None
    vectors = space_["vectors"] if retrieval["method"] in ("dense", "hybrid") else None
    reranking = config["rerank"]["method"] == "llm"
    # Reranking retrieves more candidates than top-k and lets the model choose among them.
    params = {**retrieval, "top_k": max(retrieval["top_k"], config["rerank"]["candidates"])} if reranking else retrieval
    ranked = rank(question, query_vector, vectors, bm25, params, subset,
                  more=list(zip(queries[1:], query_vectors[1:])))
    stages.append({"stage": "retrieve", "status": "done", "ms": _ms(started),
                   "candidates": len(space_["chunks"]) if subset is None else len(subset),
                   "selected": sum(1 for r in ranked if r["used"])})
    if not reranking:
        stages.append({"stage": "rerank", "status": "skipped"})
        return ranked
    started = time.perf_counter()
    ranked, reused = _rerank(repo, config, space_, question, ranked)
    stages.append({"stage": "rerank", "status": "done", "ms": _ms(started), "model": config["generation"]["model"],
                   "selected": sum(1 for r in ranked if r["used"]),
                   "candidates": sum(1 for r in ranked if r["rerank"] is not None), "reused": reused})
    return ranked


def _rerank(repo, config: dict, space_: dict, question: str, ranked: list[dict]) -> tuple[list[dict], bool]:
    """The candidates in the model's order, its first top-k used; the rest as retrieval left them."""
    candidates = [row for row in ranked if row["used"]]
    if not candidates:
        return ranked, True
    texts = [space_["chunks"][row["index"]]["body"] for row in candidates]
    top_k = config["retrieval"]["top_k"]
    try:
        order, reused = _model_call(lambda: techniques.rerank(repo, config, question, texts, top_k))
    except ValueError as error:
        raise PipelineError("rerank_unreadable") from error
    reordered = [{**candidates[i], "used": position < top_k, "reason": None if position < top_k else "reranked_out",
                  "rerank": position + 1} for position, i in enumerate(order)]
    rest = [{**row, "rerank": None} for row in ranked if not row["used"]]
    return reordered + rest, reused


def sources_of(config: dict, space_: dict, ranked: list[dict]) -> tuple[list[dict], str]:
    """Context assembly over the used candidates: (sources, context text). With parent
    expansion, each hit brings the chunks next to it in its document, just below the hit's
    score so hits stay ahead, and touching chunks are joined into one source."""
    chunks, around = space_["chunks"], config["context"]["neighbors"]
    picked: dict[int, dict] = {}

    def pick(i: int, score: float) -> None:
        if i in picked and picked[i]["score"] >= score:
            return
        chunk = chunks[i]
        per_char = chunk["tokens"] / max(1, len(chunk["prefix"]) + len(chunk["body"]))
        picked[i] = {**chunk, "score": score, "tokens_per_char": per_char}

    used = [row for row in ranked if row["used"]]
    for row in used:
        pick(row["index"], row["score"])
    for row in used if around else []:
        i = row["index"]
        for j in range(i - around, i + around + 1):
            if j != i and 0 <= j < len(chunks) and chunks[j]["doc_id"] == chunks[i]["doc_id"] and j not in picked:
                pick(j, row["score"] - 1e-9 * abs(j - i))
    ordered = sorted(picked.values(), key=lambda c: -c["score"])
    params = {**config["context"], "merge_adjacent": config["context"]["merge_adjacent"] or bool(around)}
    return context.assemble(ordered, params)


def _retrieve(repo, config: dict, question: str, doc_ids: list[int] | None, stages: list[dict]) -> tuple:
    """Stages up to and including Context. Returns (space, ranked, sources, system, user)."""
    stages.append({"stage": "condense", "status": "skipped"})
    space_ = space(repo, config, doc_ids)
    ranked = search(repo, config, space_, question, stages)
    started = time.perf_counter()
    sources, block = sources_of(config, space_, ranked)
    system = answer.system_prompt(config["generation"]["strict"])
    user = answer.user_prompt(block, question)
    stages.append({"stage": "context", "status": "done", "ms": _ms(started), "sources": len(sources),
                   "tokens": sum(round(len(s["body"]) * s["tokens_per_char"]) for s in sources)})
    return space_, ranked, sources, system, user


def estimate(repo, config: dict, question: str, doc_ids: list[int] | None = None) -> dict:
    """What answering would cost: input tokens (counted by Claude for the API) and dollars.
    Retrieves without transform and rerank: asking for an estimate never calls a model."""
    plain = {**config, "query": {**config["query"], "transform": "none"}, "rerank": {**config["rerank"], "method": "none"}}
    _, _, _, system, user = _retrieve(repo, plain, question, doc_ids, [])
    g = config["generation"]
    if g["backend"] == "api":
        try:
            input_tokens = claude_api.count_prompt(repo, g["model"], system, [{"role": "user", "content": user}])
        except LlmError as error:
            raise PipelineError(f"llm.{error.code}", **error.params) from error
        counted = True
    else:
        input_tokens, counted = ollama_llm.estimate_prompt_tokens(system, [{"role": "user", "content": user}]), False
    paid = g["backend"] == "api"
    # Query transform and rerank ask the same model first (estimated, as their prompts are not known yet).
    extra = techniques.calls(config)
    extra_in, extra_out = sum(c[1] for c in extra), sum(c[3] for c in extra)
    return {"backend": g["backend"], "model": g["model"], "input_tokens": input_tokens, "counted": counted,
            "max_output_tokens": g["max_tokens"], "extra_calls": len(extra),
            "cost_input_usd": pricing.cost(g["model"], input_tokens + extra_in) if paid else 0.0,
            "cost_max_usd": pricing.cost(g["model"], input_tokens + extra_in, g["max_tokens"] + extra_out) if paid else 0.0,
            "priced": pricing.known(g["model"]), "paid": paid}


def run(repo, config: dict, question: str, doc_ids: list[int] | None = None, confirmed: bool = False) -> dict:
    """Runs one question. The Claude API backend needs `confirmed`, after the user saw `estimate`."""
    if config["generation"]["backend"] == "api" and not confirmed:
        raise NeedsConfirmation(estimate(repo, config, question, doc_ids))
    stages: list[dict] = []
    space, ranked, sources, system, user = _retrieve(repo, config, question, doc_ids, stages)

    numbers = {chunk_id: source["n"] for source in sources for chunk_id in source["chunk_ids"]}
    page_lists: dict[int, list[dict]] = {}

    def pages(doc_id: int) -> list[dict]:
        if doc_id not in page_lists:
            page_lists[doc_id] = repo.document_pages(doc_id)
        return page_lists[doc_id]

    retrieved = []
    for position, row in enumerate(ranked, 1):
        chunk = space["chunks"][row["index"]]
        retrieved.append({**{k: chunk[k] for k in ("id", "doc_id", "filename", "page", "heading", "body",
                                                   "raw_start", "raw_end", "tokens")},
                          "page_end": library.page_range(pages(chunk["doc_id"]), chunk["raw_start"],
                                                         chunk["raw_end"])[1],
                          "rank": position, "dense": row["dense"], "bm25": row["bm25"], "score": row["score"],
                          "used": row["used"], "reason": row["reason"], "source": numbers.get(chunk["id"])})

    g = config["generation"]
    prompt = {"system": system, "user": user, "num_ctx": g["num_ctx"] if g["backend"] == "ollama" else None,
              "tokens_est": ollama_llm.estimate_prompt_tokens(system, [{"role": "user", "content": user}])}
    result = {"stages": stages, "retrieved": retrieved, "prompt": prompt, "answer": None, "error": None}
    if not sources:
        stages.append({"stage": "answer", "status": "skipped"})
        result["answer"] = {"text": "", "not_found": True, "citations": [], "unknown": [], "reason": "no_sources"}
        return result

    started = time.perf_counter()
    try:
        reply = complete(repo, generation(config), system, [{"role": "user", "content": user}], purpose="playground")
    except LlmError as error:
        stages.append({"stage": "answer", "status": "failed", "ms": _ms(started), "model": g["model"]})
        result["error"] = {"code": f"llm.{error.code}", "params": error.params}
        return result
    stages.append({"stage": "answer", "status": "done", "ms": reply.latency_ms, "model": reply.model,
                   # All input the model read: the CLI reports most of it as cache reads and writes.
                   "backend": reply.backend, "tokens_out": reply.output_tokens,
                   "tokens_in": reply.input_tokens + reply.cache_read_tokens + reply.cache_write_tokens,
                   "cost_usd": reply.cost_usd, "api_equiv_usd": reply.api_equiv_usd, "warnings": reply.warnings})
    result["answer"] = answer.read(reply.text, sources)
    place_citations(repo, result["answer"], pages)
    return result


def place_citations(repo, read: dict, pages) -> None:
    """Gives each citation its page range and the page to open first: the one whose
    text best matches the sentences citing it (a source often spans several slides)."""
    texts: dict[int, str] = {}
    for citation in read["citations"]:
        doc_pages = pages(citation["doc_id"])
        start, end = citation["raw_start"], citation["raw_end"]
        first, last = library.page_range(doc_pages, start, end)
        citation["page"], citation["page_end"], citation["focus_page"] = first, last, first
        if last > first:
            if citation["doc_id"] not in texts:
                texts[citation["doc_id"]] = text.symbols(repo.document_text(citation["doc_id"]))
            raw = texts[citation["doc_id"]]
            covered = [(p["page_no"], raw[max(start, p["raw_start"]):min(end, p["raw_end"])])
                       for p in doc_pages[first - 1:last]]
            citation["focus_page"] = answer.best_page(answer.cited_text(read["text"], citation["n"]), covered)
