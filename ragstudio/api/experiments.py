"""Experiments: sweeps over an eval set, their runs, the leader and its confirmation on test."""

from fastapi import APIRouter, Request
from pydantic import BaseModel

from ..core import experiments, pipeline, settings
from ..core.evals import score
from . import ApiError

router = APIRouter()


class SweepBody(BaseModel):
    eval_set_id: int
    base: dict | None = None
    grid: dict
    name: str | None = None
    judge: dict | None = None      # {backend, model}: answer every question and grade the answers
    confirmed: bool = False


class ConfirmBody(BaseModel):
    metric: str = "recall"
    confirmed: bool = False


class ResumeBody(BaseModel):
    confirmed: bool = False


def _experiment_or_404(repo, experiment_id: int) -> dict:
    experiment = repo.experiment(experiment_id)
    if experiment is None:
        raise ApiError(404, "experiment_not_found")
    return experiment


def _sweep(repo, body: SweepBody) -> dict:
    if repo.eval_set(body.eval_set_id) is None:
        raise ApiError(404, "eval_set_not_found")
    try:
        settings.validate("models.judge", body.judge)
    except settings.InvalidSetting as error:
        raise ApiError(422, "experiment.bad_judge") from error
    try:
        return pipeline.normalize(body.base)
    except pipeline.ConfigError as error:
        raise ApiError(422, f"config.{error.code}", **error.params) from error


def _failure(error: experiments.ExperimentError) -> ApiError:
    status = 409 if error.code in ("already_running", "nothing_pending", "no_leader", "nothing_to_compare") else 422
    return ApiError(status, f"experiment.{error.code}", **error.params)


@router.get("/experiments")
def list_experiments(request: Request) -> dict:
    jobs = request.app.state.jobs
    found = [{**e, "running": experiments.running(jobs, e["id"])} for e in request.app.state.repo.experiments()]
    return {"experiments": found, "sweepable": experiments.SWEEPABLE, "quality": experiments.QUALITY,
            "costs": experiments.COSTS, "max_runs": experiments.MAX_RUNS}


@router.post("/experiments/estimate")
def estimate(body: SweepBody, request: Request) -> dict:
    repo = request.app.state.repo
    base = _sweep(repo, body)
    try:
        return experiments.estimate(repo, base, body.grid, body.eval_set_id, body.judge)
    except experiments.ExperimentError as error:
        raise _failure(error) from error


@router.post("/experiments")
def create(body: SweepBody, request: Request) -> dict:
    """Stores the sweep with its pending runs and starts running them."""
    repo = request.app.state.repo
    base = _sweep(repo, body)
    judge = {"backend": body.judge["backend"], "model": body.judge["model"]} if body.judge else None
    try:
        expanded = experiments.expand(base, body.grid, bool(judge))
    except experiments.ExperimentError as error:
        raise _failure(error) from error
    if not expanded["runs"]:
        raise ApiError(422, "experiment.no_runs")
    if not score.scorable(repo.eval_questions(body.eval_set_id), "train", bool(judge)):
        raise ApiError(409, "nothing_to_score")
    if not body.confirmed:
        estimate = experiments.estimate(repo, base, body.grid, body.eval_set_id, judge)
        if estimate["paid"]:
            raise ApiError(409, "confirm_required", estimate=estimate)
    name = (body.name or "").strip()[:120] or repo.eval_set(body.eval_set_id)["name"]
    experiment_id = repo.create_experiment(name, body.eval_set_id, base, body.grid, expanded["runs"], judge,
                                           experiments.condense_slot(repo))
    job = experiments.start(repo, request.app.state.jobs, repo.experiment(experiment_id))
    return {"id": experiment_id, "job": request.app.state.jobs.get(job.id)}


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: int, request: Request, metric: str = "recall", axis: str = "context") -> dict:
    """Runs (without per-question results), the train analysis, parameter curves, the test confirmation."""
    repo = request.app.state.repo
    experiment = _experiment_or_404(repo, experiment_id)
    runs = repo.experiment_runs(experiment_id, with_results=True)
    judged = bool(experiment["judge"])
    try:
        analysis = experiments.analyze(runs, metric, axis)
    except experiments.ExperimentError as error:
        raise _failure(error) from error
    found = {"experiment": {**experiment, "running": experiments.running(request.app.state.jobs, experiment_id)},
             "analysis": analysis,
             "curves": experiments.curves(runs, experiment["grid"], analysis["leader"], metric, judged),
             "confirmation": experiments.confirmation(experiment, runs, metric),
             "test_questions": len(score.scorable(repo.eval_questions(experiment["eval_set_id"]), "test", judged))}
    for run in runs:
        run.pop("results")
        run["config"] = pipeline.normalize(run["config"])     # comparable with the active one
    found["runs"] = runs
    return found


def _confirm_paid(repo, experiment: dict, runs: list[dict], confirmed: bool) -> None:
    """Refuses runs that call a paid model until the user has seen what they cost."""
    if runs and not confirmed:
        plan = experiments.pending_plan(repo, experiment, runs)
        if plan["paid"]:
            raise ApiError(409, "confirm_required", estimate=plan)


@router.post("/experiments/{experiment_id}/run")
def resume(experiment_id: int, request: Request, body: ResumeBody | None = None) -> dict:
    """Runs whatever is pending or failed: a sweep interrupted by closing the app goes on from there."""
    repo = request.app.state.repo
    experiment = _experiment_or_404(repo, experiment_id)
    _confirm_paid(repo, experiment, experiments.pending(repo, experiment_id), body and body.confirmed)
    try:
        job = experiments.start(repo, request.app.state.jobs, experiment)
    except experiments.ExperimentError as error:
        raise _failure(error) from error
    return {"job": request.app.state.jobs.get(job.id)}


@router.post("/experiments/{experiment_id}/confirm")
def confirm(experiment_id: int, body: ConfirmBody, request: Request) -> dict:
    """Runs the train leader and its challenger on the test split."""
    repo = request.app.state.repo
    experiment = _experiment_or_404(repo, experiment_id)
    if not score.scorable(repo.eval_questions(experiment["eval_set_id"]), "test", bool(experiment["judge"])):
        raise ApiError(409, "experiment.no_test_questions")
    # Refused before anything is stored: runs added now would sit pending until the next resume.
    if experiments.running(request.app.state.jobs, experiment_id):
        raise ApiError(409, "experiment.already_running")
    try:
        wanted = experiments.confirm_runs(experiment, repo.experiment_runs(experiment_id, with_results=True),
                                          body.metric)
        _confirm_paid(repo, experiment, wanted + experiments.pending(repo, experiment_id), body.confirmed)
        if wanted:
            repo.add_experiment_runs(experiment_id, wanted)
        job = experiments.start(repo, request.app.state.jobs, experiment)
    except experiments.ExperimentError as error:
        raise _failure(error) from error
    return {"job": request.app.state.jobs.get(job.id)}


@router.get("/experiments/{experiment_id}/compare")
def compare(experiment_id: int, a: int, b: int, request: Request, metric: str = "recall") -> dict:
    """Two runs question by question, with the paired difference of `metric`."""
    repo = request.app.state.repo
    experiment = _experiment_or_404(repo, experiment_id)
    if metric not in experiments.QUALITY:
        raise ApiError(422, "experiment.unknown_metric", metric=metric)
    runs = {r["id"]: r for r in repo.experiment_runs(experiment_id, with_results=True)}
    if a not in runs or b not in runs or runs[a]["status"] != "done" or runs[b]["status"] != "done":
        raise ApiError(404, "run_not_found")
    questions = {q["id"]: q for q in repo.eval_questions(experiment["eval_set_id"])}
    left = {r["question_id"]: r for r in runs[a]["results"]}
    right = {r["question_id"]: r for r in runs[b]["results"]}
    rows = [{"question_id": qid, "question": questions[qid]["question"] if qid in questions else None,
             "kind": (left.get(qid) or right.get(qid))["kind"], "a": left.get(qid), "b": right.get(qid)}
            for qid in sorted(set(left) | set(right))]
    return {"a": a, "b": b, "metric": metric, "rows": rows,
            "difference": experiments.paired(runs[a], runs[b], metric)}


@router.post("/experiments/{experiment_id}/export")
def export(experiment_id: int, request: Request) -> dict:
    """Writes the experiment with every run and per-question result as JSON to Downloads."""
    repo = request.app.state.repo
    return {"path": experiments.write_export(repo, _experiment_or_404(repo, experiment_id))}


@router.post("/experiments/runs/{run_id}/activate")
def activate(run_id: int, request: Request) -> dict:
    """Makes a run's configuration the active one (what Ask mode will answer with)."""
    repo = request.app.state.repo
    run = repo.experiment_run(run_id)
    if run is None:
        raise ApiError(404, "run_not_found")
    experiment = repo.experiment(run["experiment_id"])
    # A run stored before a stage was added lacks it; the setting holds a complete configuration.
    value = {"config": pipeline.normalize(run["config"]), "label": f"{experiment['name']} #{run['seq']}"[:200]}
    repo.set_setting("pipeline.active", value)
    return {"active": value}


@router.delete("/experiments/{experiment_id}")
def delete(experiment_id: int, request: Request) -> dict:
    repo = request.app.state.repo
    _experiment_or_404(repo, experiment_id)
    if experiments.running(request.app.state.jobs, experiment_id):
        raise ApiError(409, "experiment.already_running")
    repo.delete_experiment(experiment_id)
    return {"deleted": experiment_id}
