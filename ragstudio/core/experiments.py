"""Experiments: sweep configurations over an eval set and find what is measurably better.

A sweep is a base configuration plus a grid {"stage.field": [values]}. Every
combination is one run on the train split. Combinations that only differ in a
setting the method ignores (alpha for BM25, say) are the same run, kept once.

Runs are stored `pending` first and finished one by one by a job, so an
interrupted sweep resumes by starting it again. Retrieval metrics need no
model calls beyond embeddings, which are local (Ollama) and cached, and
follow-up rewrites, cached per question. A judged experiment also answers every
question and has its judge grade the answers (evals/judge.py); the judge is
fixed when the experiment is made, and so is the model that
rewrites follow-ups. The estimate says what that costs before anything runs.
Routing reads the document summaries as they are when a run runs, so each run
records which ones it read, and runs that read different ones are flagged.

Statistics: each run's metric has a bootstrap interval; the leader is compared
with every other run *pairwise*, on the questions both answered, which is what
"no measurable difference" means here. Pairing removes the spread between
easy and hard questions, so it detects real differences that two overlapping
intervals would hide.
"""

import copy
import itertools
import json
import re
from pathlib import Path

from .. import config as app_config
from . import chat, evals, index, jobs as jobs_, pipeline, playground, pricing, summaries, tokens
from .embed import EmbedError, cache
from .evals import judge, score

# What a sweep may vary, in the order the sweep builder lists it.
SWEEPABLE = (
    "chunking.strategy", "chunking.size", "chunking.overlap", "chunking.min_size", "chunking.unit",
    "chunking.prepend_title", "chunking.prepend_heading", "chunking.breakpoint", "contextual.method",
    "parsing.headers", "parsing.dehyphenate",
    "embedding.model",
    "routing.top_n",
    "retrieval.method", "retrieval.top_k", "retrieval.min_score", "retrieval.fusion", "retrieval.rrf_k",
    "retrieval.alpha", "retrieval.k1", "retrieval.b", "retrieval.fold", "retrieval.stem",
    "retrieval.mmr", "retrieval.mmr_lambda", "retrieval.fetch_k",
    "query.transform", "query.variants", "rerank.method", "rerank.candidates",
    "context.max_tokens", "context.order", "context.merge_adjacent", "context.neighbors",
    # Only judged experiments answer, so only they can tell generation settings apart.
    "generation.model", "generation.strict", "generation.temperature", "generation.max_tokens",
)
RETRIEVAL_QUALITY = ("recall", "hit", "mrr", "ndcg", "doc_hit", "precision")
QUALITY = RETRIEVAL_QUALITY + judge.METRICS                          # higher is better
COSTS = ("context", "latency_ms", "usd")                             # lower is better
MAX_RUNS = 200
MAX_VALUES = 12
# Tokens of instructions and question around the context, for the $ axis.
PROMPT_TOKENS = 200
# Embedding speed until this machine has measured one (tokens per second, bge-m3 on a laptop GPU).
DEFAULT_EMBED_RATE = 2000
QUERY_EMBED_SECONDS = 0.3


class ExperimentError(Exception):
    def __init__(self, code: str, **params):
        super().__init__(code)
        self.code = code
        self.params = params


# Expanding a sweep ---------------------------------------------------------

def _set(config: dict, key: str, value) -> None:
    stage, field = key.split(".")
    config.setdefault(stage, {})[field] = value


def effective(config: dict, judged: bool = False) -> str:
    """What the metrics can depend on, as canonical JSON: two configurations with the
    same effective form give the same results. Generation counts only when answers are judged."""
    r = config["retrieval"]
    keep = {"method", "top_k"}
    vectors = r["method"] in ("dense", "hybrid")
    if vectors:
        keep |= {"min_score", "mmr"} | ({"mmr_lambda", "fetch_k"} if r["mmr"] else set())
    if r["method"] in ("bm25", "hybrid"):
        keep |= {"k1", "b", "fold", "stem"}
    if r["method"] == "hybrid":
        keep |= {"fusion", "rrf_k" if r["fusion"] == "rrf" else "alpha"}
    top_n = config.get("routing", {}).get("top_n", 0)        # runs stored before routing existed lack it
    query = config.get("query", {"transform": "none"})
    rerank = config.get("rerank", {"method": "none"})
    form = {"index": pipeline.index_form(config),
            "embedding": config["embedding"] if vectors or top_n else None, "routing": top_n,
            "query": {"transform": query["transform"], "variants": query["variants"] if query["transform"] == "multi" else None},
            "rerank": rerank if rerank["method"] != "none" else None,
            "retrieval": {k: v for k, v in r.items() if k in keep}, "context": config["context"],
            "generation": config["generation"] if judged else _helper_model(config)}
    return json.dumps(form, sort_keys=True, separators=(",", ":"))


def _helper_model(config: dict) -> dict | None:
    """The answer model when query-time techniques ask it (their results depend on it), else None."""
    if config.get("query", {}).get("transform", "none") == "none" and config.get("rerank", {}).get("method", "none") == "none":
        return None
    g = config["generation"]
    return {"backend": g["backend"], "model": g["model"], "num_ctx": g["num_ctx"]}


def check_grid(grid: dict) -> dict:
    if not isinstance(grid, dict):
        raise ExperimentError("bad_grid")
    for key, values in grid.items():
        if key not in SWEEPABLE:
            raise ExperimentError("unknown_parameter", parameter=key)
        if not isinstance(values, list) or not values or len(values) > MAX_VALUES:
            raise ExperimentError("bad_values", parameter=key, max=MAX_VALUES)
        if len({json.dumps(v) for v in values}) != len(values):
            raise ExperimentError("repeated_value", parameter=key)
    return grid


def expand(base: dict, grid: dict, judged: bool = False) -> dict:
    """{runs: [{config, changes, split}], skipped: [{changes, code}], duplicates: n}."""
    check_grid(grid)
    keys = list(grid)
    count = 1
    for key in keys:
        count *= len(grid[key])
    if count > MAX_RUNS:
        raise ExperimentError("too_many_runs", count=count, max=MAX_RUNS)
    runs, skipped, seen, duplicates = [], [], set(), 0
    for values in itertools.product(*(grid[key] for key in keys)):
        changes = dict(zip(keys, values))
        candidate = copy.deepcopy(base)
        for key, value in changes.items():
            _set(candidate, key, value)
        try:
            normalized = pipeline.normalize(candidate)
        except pipeline.ConfigError as error:
            skipped.append({"changes": changes, "code": f"config.{error.code}"})
            continue
        form = effective(normalized, judged)
        if form in seen:
            duplicates += 1
            continue
        seen.add(form)
        runs.append({"config": normalized, "changes": changes, "split": "train"})
    return {"runs": runs, "skipped": skipped, "duplicates": duplicates}


# Estimate ------------------------------------------------------------------

def _embed_rate(repo, model: str) -> float:
    """Tokens per second this machine embedded at, from usage_log; a default before the first build."""
    tokens_, ms = repo.embed_throughput(model)
    return tokens_ / ms * 1000 if tokens_ >= 5000 and ms else DEFAULT_EMBED_RATE


def _approx_tokens(repo, document: dict, chunking: dict) -> float:
    """Tokens a document's chunks add up to, overlap included, before it is chunked."""
    per_token = tokens.ratio(repo, document)["chars_per_token"]
    text_tokens = document["char_count"] / per_token
    step = max(1, chunking["size"] - chunking["overlap"])
    return text_tokens * chunking["size"] / step


def estimate(repo, base: dict, grid: dict, eval_set_id: int, judge_model: dict | None = None) -> dict:
    """Grid size, what must be chunked and embedded, the model calls (follow-up rewrites; answers and
    verdicts when judged), about how long, and the cost."""
    expanded = expand(base, grid, bool(judge_model))
    questions = score.scorable(repo.eval_questions(eval_set_id), "train", bool(judge_model))
    corpus = set(evals.corpus(repo, eval_set_id))
    documents = [d for d in repo.documents() if d["id"] in corpus]
    chunked, embedded = set(), set()     # chunk sets counted, (chunk set, model) pairs counted
    to_chunk, embed_tokens, approx, error, models = 0, 0.0, False, None, set()
    situate: dict[tuple[str, str], int] = {}  # (backend, model) -> chunks to situate (contextual retrieval), at most
    for run in expanded["runs"]:
        config = run["config"]
        hash_, _ = pipeline.chunk_set_key(config)
        needs_vectors = config["retrieval"]["method"] != "bm25"
        if hash_ in chunked and (not needs_vectors or (hash_, config["embedding"]["model"]) in embedded):
            continue
        set_id = index.find_chunk_set_id(repo, config)
        stale_ids = {d["id"] for d in index.stale_documents(repo, config, set_id)} & corpus
        if hash_ not in chunked:
            chunked.add(hash_)
            to_chunk += len(stale_ids)
            contextual = config["contextual"]
            if contextual["method"] == "llm" and stale_ids:
                key = (contextual["backend"], contextual["model"])
                size = max(1, config["chunking"]["size"] - config["chunking"]["overlap"])
                per_chunk = size if config["chunking"]["unit"] == "tokens" else size / 4
                situate[key] = situate.get(key, 0) + round(sum(
                    _approx_tokens(repo, d, config["chunking"]) for d in documents if d["id"] in stale_ids) / per_chunk)
        if not needs_vectors:
            continue
        models.add(config["embedding"]["model"])
        embedded.add((hash_, config["embedding"]["model"]))
        model = config["embedding"]["model"]
        stale = [d for d in documents if d["id"] in stale_ids]
        if stale:
            approx = True
            embed_tokens += sum(_approx_tokens(repo, d, config["chunking"]) for d in stale)
        built = repo.chunks(set_id, sorted(corpus - stale_ids)) if corpus - stale_ids else []
        if built:
            try:
                texts = [index.embedded_text(c) for c in built]
                missing = cache.missing_count(repo, model, texts)
                if missing:
                    embed_tokens += sum(c["tokens"] for c in built) * missing / len(built)
            except EmbedError as failure:
                error = failure.code
    seconds = sum(embed_tokens / _embed_rate(repo, m) for m in models) / max(1, len(models))
    seconds += len(questions) * len(models) * QUERY_EMBED_SECONDS
    calls = judge.plan(repo, [r["config"] for r in expanded["runs"]], questions, judge_model)
    # Replies already kept are not asked again, so these are at most.
    calls["contextual"] = sum(situate.values())
    calls["subscription"] = calls["subscription"] or any(backend == "cli" for backend, _ in situate)
    calls["seconds"] += sum(n * judge.seconds_per_call(repo, b, m) for (b, m), n in situate.items())
    return {"runs": len(expanded["runs"]), "skipped": expanded["skipped"], "duplicates": expanded["duplicates"],
            "questions": len(questions), "documents": len(documents),
            "chunk_sets": len(chunked), "to_chunk": to_chunk,
            "embed_tokens": round(embed_tokens), "approx": approx, "seconds": round(seconds + calls["seconds"]),
            "calls": calls, "paid": calls["paid"], "cost_usd": calls["cost_usd"],
            "cost_max_usd": calls["cost_max_usd"], "embedding_error": error}


def condense_slot(repo) -> dict:
    """What an experiment fixes of the follow-up rewriter when it is made: the Models slot
    (None: each run's answer model rewrites)."""
    return {"slot": repo.settings()["models.condense"]}


def rewriter_settings(repo, experiment: dict) -> dict:
    """Settings with the experiment's own rewriter slot; the live one for experiments made
    before it was fixed."""
    settings = repo.settings()
    if experiment.get("condense") is not None:
        settings["models.condense"] = experiment["condense"]["slot"]
    return settings


def pending_plan(repo, experiment: dict, runs: list[dict]) -> dict:
    """The model calls finishing `runs` of an experiment takes (for the confirmation before paying)."""
    judged = experiment["judge"]
    questions = repo.eval_questions(experiment["eval_set_id"])
    by_split: dict[str, list[dict]] = {}
    for run in runs:
        by_split.setdefault(run["split"], []).append(pipeline.normalize(run["config"]))
    settings = rewriter_settings(repo, experiment)
    found = [judge.plan(repo, configs, score.scorable(questions, split, bool(judged)), judged, settings)
             for split, configs in by_split.items()]
    return {"paid": any(f["paid"] for f in found), "priced": all(f["priced"] for f in found),
            **{key: sum(f[key] for f in found)
               for key in ("cost_usd", "cost_max_usd", "seconds", "answers", "judgments", "rewrites", "helpers")}}


# Running -------------------------------------------------------------------

def _label(changes: dict) -> str:
    """"size=512, method=bm25"; a field name two stages share keeps its stage ("contextual.method")."""
    fields = [k.split(".")[1] for k in changes]
    return ", ".join(f"{k if fields.count(k.split('.')[1]) > 1 else k.split('.')[1]}={v}"
                     for k, v in changes.items()) or "base"


KEPT = ("question_id", "kind", "top", "latency_ms", "asked", *score.ALL_METRICS)
KEPT_JUDGED = ("answer", "not_found", "verdict", "answer_usage", "judge_usage")


def run_one(repo, experiment: dict, run: dict) -> dict:
    """Builds what the run's configuration needs on the tuning corpus and scores it (answering and
    judging too, in a judged experiment). A job item. A question that fails fails the run, so every
    finished run of an experiment covers the same questions; resuming retries it."""
    eval_set_id, judge_model = experiment["eval_set_id"], experiment["judge"]
    started = app_config.utc_now()
    item = f"#{run['seq']} {_label(run['changes'])}"
    config = pipeline.normalize(run["config"])      # runs stored before a stage existed lack it

    def fail(code: str) -> dict:
        repo.finish_experiment_run(run["id"], "failed", error_code=code, started_at=started)
        return {"item": item, "status": "failed", "code": code}

    questions = score.scorable(repo.eval_questions(eval_set_id), run["split"], bool(judge_model))
    if not questions:
        return fail("nothing_to_score")
    corpus = sorted(evals.corpus(repo, eval_set_id))
    set_id = index.chunk_set_id(repo, config)
    for document in repo.documents():
        if document["id"] in corpus:
            built = index.build_document(repo, config, set_id, document)      # may raise jobs.Stopped
            if built["status"] != "done":
                return fail(built.get("code", "unexpected"))
    try:
        space = playground.space(repo, config, corpus)
        rewriter = chat.condense_generation(rewriter_settings(repo, experiment), config)
        routed_with = summaries.fingerprint(repo, corpus) if config["routing"]["top_n"] else None
        results = []
        for question in questions:
            jobs_.check_stop()       # the run stays pending; resuming scores it again
            result = score.score_question(repo, config, space, question, rewriter, judge_model)
            if result["status"] != "done":
                return fail(result["code"])
            results.append(result)
    except playground.PipelineError as error:
        return fail(error.code)
    kept = [{k: r.get(k) for k in KEPT + (KEPT_JUDGED if judge_model else ())} for r in results]
    summary = score.summarize(results, config["retrieval"]["top_k"])
    if routed_with:
        summary["summaries"] = routed_with
    repo.finish_experiment_run(run["id"], "done", summary=summary, results=kept, chunks=len(space["chunks"]),
                               started_at=started)
    return {"item": item, "status": "done"}


def _slow(config: dict) -> bool:
    """Whether building the run's index asks a model once per chunk (contextual retrieval)."""
    return config.get("contextual", {}).get("method", "none") != "none"


def pending(repo, experiment_id: int) -> list[dict]:
    """Runs still to do (failed ones are retried), grouped so each chunk set is built once, and
    the ones without a model call per chunk first: stopped early, a sweep has its quick runs."""
    runs = [r for r in repo.experiment_runs(experiment_id) if r["status"] != "done"]
    return sorted(runs, key=lambda r: (_slow(r["config"]), pipeline.chunk_set_key(r["config"])[0],
                                       r["config"]["embedding"]["model"], r["seq"]))


_running: dict[tuple[int, int], int] = {}    # (id of the Jobs, experiment id) -> job id


def running(jobs, experiment_id: int) -> bool:
    job = jobs.get(_running.get((id(jobs), experiment_id), -1))
    return bool(job and job["status"] in ("queued", "running"))


def start(repo, jobs, experiment: dict):
    """Starts (or resumes) an experiment's unfinished runs as one job."""
    if running(jobs, experiment["id"]):
        raise ExperimentError("already_running")
    runs = pending(repo, experiment["id"])
    if not runs:
        raise ExperimentError("nothing_pending")
    job = jobs.start("experiment", runs, run=lambda run: run_one(repo, experiment, run),
                     label=lambda run: f"#{run['seq']} {_label(run['changes'])}")
    _running[(id(jobs), experiment["id"])] = job.id
    return job


# Analysis ------------------------------------------------------------------

def paired(a: dict, b: dict, metric: str, samples: int = score.BOOTSTRAP_SAMPLES, seed: int = 0) -> dict:
    """Bootstrap interval of mean(a - b) over the questions both runs scored."""
    left = {r["question_id"]: r[metric] for r in a["results"] if r.get(metric) is not None}
    right = {r["question_id"]: r[metric] for r in b["results"] if r.get(metric) is not None}
    shared = sorted(set(left) & set(right))
    if not shared:
        return {"mean": None, "low": None, "high": None, "n": 0}
    found = score.interval([left[q] - right[q] for q in shared], samples, seed)
    return {**found, "n": len(shared)}


def _verdict(difference: dict) -> str:
    """'better' / 'worse' when the paired interval excludes zero, else 'same'."""
    if difference["mean"] is None:
        return "same"
    if difference["low"] > 0:
        return "better"
    if difference["high"] < 0:
        return "worse"
    return "same"


def _cost(run: dict, axis: str) -> float | None:
    metrics = run["summary"]["metrics"]
    if axis == "usd":
        model = run["config"]["generation"]["model"]
        if not pricing.known(model):
            return None
        return pricing.cost(model, round(metrics["context"]["mean"]) + PROMPT_TOKENS) * 1000
    return metrics[axis]["mean"]


def pareto(points: list[tuple[int, float, float]]) -> set[int]:
    """Ids of (id, cost, quality) points no other point beats: cheaper-or-equal and better-or-equal, one strictly."""
    front = set()
    for id_, cost, quality in points:
        if not any((c <= cost and q >= quality) and (c < cost or q > quality) for _, c, q in points):
            front.add(id_)
    return front


def analyze(runs: list[dict], metric: str, axis: str, split: str = "train") -> dict:
    """Leader, pairwise verdicts against it, cost and Pareto front for the done runs of a split."""
    if metric not in QUALITY:
        raise ExperimentError("unknown_metric", metric=metric)
    if axis not in COSTS:
        raise ExperimentError("unknown_cost", cost=axis)
    done = [r for r in runs if r["split"] == split and r["status"] == "done" and r["summary"]["n"]
            and r["summary"]["metrics"].get(metric, {}).get("mean") is not None]
    rows = {r["id"]: {"run_id": r["id"], "quality": r["summary"]["metrics"][metric], "cost": _cost(r, axis)}
            for r in done}
    if not done:
        return {"metric": metric, "axis": axis, "leader": None, "rows": rows, "same": 0, "cost_available": True,
                "mixed_summaries": False}
    leader = max(done, key=lambda r: (r["summary"]["metrics"][metric]["mean"], -(rows[r["id"]]["cost"] or 0)))
    same = 0
    for run in done:
        row = rows[run["id"]]
        if run is leader:
            row["verdict"], row["difference"] = "best", None
            continue
        row["difference"] = paired(leader, run, metric)
        row["verdict"] = "same" if _verdict(row["difference"]) == "same" else "worse"
        same += row["verdict"] == "same"
    cost_available = all(row["cost"] is not None for row in rows.values())
    # Routing read the summaries as they were when each run ran (any split: confirmation compares too).
    routed = {r["summary"].get("summaries") for r in runs if r["status"] == "done" and r["summary"]}
    mixed_summaries = len(routed - {None}) > 1
    front = pareto([(i, row["cost"], row["quality"]["mean"]) for i, row in rows.items()]) if cost_available else set()
    for i, row in rows.items():
        row["pareto"] = i in front
    return {"metric": metric, "axis": axis, "leader": leader["id"], "rows": rows, "same": same,
            "cost_available": cost_available, "mixed_summaries": mixed_summaries}


def curves(runs: list[dict], grid: dict, leader_id: int | None, metric: str, judged: bool = False) -> list[dict]:
    """For each swept parameter: the metric over its values with everything else as in the leader."""
    by_form = {effective(r["config"], judged): r for r in runs if r["split"] == "train" and r["status"] == "done"}
    leader = next((r for r in runs if r["id"] == leader_id), None)
    if leader is None:
        return []
    found = []
    for key, values in grid.items():
        if len(values) < 2:
            continue
        points = []
        for value in values:
            candidate = copy.deepcopy(leader["config"])
            _set(candidate, key, value)
            try:
                run = by_form.get(effective(pipeline.normalize(candidate), judged))
            except pipeline.ConfigError:
                run = None
            measured = run["summary"]["metrics"].get(metric) if run else None
            points.append({"value": value, "run_id": run["id"] if run else None,
                           "quality": measured if measured and measured["mean"] is not None else None})
        found.append({"parameter": key, "points": points})
    return found


def _train_leader(runs: list[dict], metric: str) -> dict | None:
    analysis = analyze(runs, metric, "context")
    return next((r for r in runs if r["id"] == analysis["leader"]), None) if analysis["leader"] is not None else None


def _challenger(experiment: dict, runs: list[dict], leader: dict, metric: str) -> dict:
    """What challenges the train leader on test: the base configuration, or, when the leader *is*
    the base, the train runner-up on `metric`. {config, changes}; ExperimentError when there is none."""
    judged = bool(experiment["judge"])
    base = pipeline.normalize(experiment["base"])
    if effective(base, judged) != effective(leader["config"], judged):
        return {"config": base, "changes": {}}
    # Only runs with a value for the metric can be the runner-up (a judged metric may have none).
    others = sorted((r for r in runs if r["split"] == "train" and r["status"] == "done" and r is not leader
                     and (r["summary"]["metrics"].get(metric) or {}).get("mean") is not None),
                    key=lambda r: -r["summary"]["metrics"][metric]["mean"])
    if not others:
        raise ExperimentError("nothing_to_compare")
    return {"config": others[0]["config"], "changes": others[0]["changes"]}


def confirm_runs(experiment: dict, runs: list[dict], metric: str) -> list[dict]:
    """The test-split runs that confirm the train leader: the leader and its challenger
    (`_challenger`). Runs already on test are not repeated."""
    leader = _train_leader(runs, metric)
    if leader is None:
        raise ExperimentError("no_leader")
    judged = bool(experiment["judge"])
    challenger = _challenger(experiment, runs, leader, metric)
    on_test = {effective(r["config"], judged) for r in runs if r["split"] == "test"}
    wanted = [{"config": leader["config"], "changes": leader["changes"], "split": "test"},
              {**challenger, "split": "test"}]
    return [w for w in wanted if effective(w["config"], judged) not in on_test]


def confirmation(experiment: dict, runs: list[dict], metric: str) -> dict | None:
    """How the train leader did on test against its challenger: both intervals and the paired verdict.

    The challenger is looked up by its configuration, not taken as "the other test run": confirming
    under several metrics leaves more than two runs on test, earlier leaders among them."""
    leader = _train_leader(runs, metric)
    if leader is None:
        return None
    judged = bool(experiment["judge"])
    try:
        wanted = effective(_challenger(experiment, runs, leader, metric)["config"], judged)
    except ExperimentError:
        return {"status": "not_run", "leader": leader["id"]}
    form = effective(leader["config"], judged)
    test = [r for r in runs if r["split"] == "test"]
    winner = next((r for r in test if effective(r["config"], judged) == form), None)
    challenger = next((r for r in test if effective(r["config"], judged) == wanted), None)
    if winner is None or challenger is None:
        return {"status": "not_run", "leader": leader["id"]}
    if winner["status"] != "done" or challenger["status"] != "done":
        return {"status": "running" if "pending" in (winner["status"], challenger["status"]) else "failed",
                "leader": leader["id"], "winner": winner["id"], "challenger": challenger["id"]}
    difference = paired(winner, challenger, metric)
    return {"status": "done", "leader": leader["id"], "winner": winner["id"], "challenger": challenger["id"],
            "winner_quality": winner["summary"]["metrics"][metric],
            "challenger_quality": challenger["summary"]["metrics"][metric],
            "difference": difference, "verdict": _verdict(difference)}


# Export --------------------------------------------------------------------

def export(repo, experiment: dict) -> dict:
    runs = repo.experiment_runs(experiment["id"], with_results=True)
    return {"format": "ragstudio.experiment/1", "exported_at": app_config.utc_now(), "experiment": experiment,
            "runs": runs}


def export_path(experiment: dict) -> Path:
    """Downloads/RAG Studio - <name> - <date>.json, without characters Windows refuses in names."""
    folder = Path.home() / "Downloads"
    if not folder.is_dir():
        folder = app_config.home()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", experiment["name"]).strip() or "experiment"
    stamp = app_config.utc_now()[:10]
    target = folder / f"RAG Studio - {name} - {stamp}.json"
    counter = 2
    while target.exists():
        target = folder / f"RAG Studio - {name} - {stamp} ({counter}).json"
        counter += 1
    return target


def write_export(repo, experiment: dict) -> str:
    target = export_path(experiment)
    target.write_text(json.dumps(export(repo, experiment), ensure_ascii=False, indent=1), encoding="utf-8")
    return str(target)

