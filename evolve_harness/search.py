"""Proposal-centric OpenEvolve orchestration with independent evaluation clocks.

python -m evolve_harness --problem package.module:PROBLEM --output RUN_DIR [options]
previews the frozen settings without inference; add --run to start billable
evolution, --pause to stop a live run at its next boundary, or --assess for the
one-time final test of a completed run.
"""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from copy import copy
from dataclasses import asdict, fields, replace
from functools import partial
from itertools import product
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import sys
import uuid

import numpy as np
import openevolve
from openevolve import OpenEvolve
from openevolve.database import Program, ProgramDatabase

from evolve_harness import elites, league_components, resume, schedule
from evolve_harness.attempts import (
    DEFAULT_INFRASTRUCTURE_ATTEMPTS, RecordedEvaluator, infrastructure_attempts as validate_infrastructure_attempts,
    retry_call,
)
from evolve_harness.evaluator import CONTEXT_ENV
from evolve_harness.initialization import initialize, reuse as reuse_initialization
from evolve_harness.journal import controller_logs, record_generations
from evolve_harness.league import FINAL, League, LeagueEvaluator, LeagueSettings
from evolve_harness.llm.accounting import USAGE_DIRECTORY, write_usage_summary
from evolve_harness.llm.config import DEFAULT_CONFIG, PROFILES, describe_llm_config, load_llm_config
from evolve_harness.pairwise import cases_for, game_jobs, group_pairs, identity, play_groups, source
from evolve_harness.problem import InvalidCandidate, load_problem
from evolve_harness.prompts import CompactPromptSampler, FEEDBACK_MAX_BYTES, feedback_artifacts, feedback_limit
from evolve_harness.rationale import DEFAULT_RATIONALE_INCLUSION_PROBABILITY, inclusion_probability
from evolve_harness.records import digest, record_failure, save_json, sha256

HERE = Path(__file__).resolve().parent
TEMPLATES = HERE / "templates"
LEAGUE_OPTIONS = {
    "recent_champions": "Most recent champions in each league",
    "older_champions": "Older champions drawn at random into each league",
    "population_draws": "Current population sources outside the league drawn at random",
    "champions_per_round": "Top distinct sources crowned champion at each round boundary, across all islands",
}
# Backend modules this fork changes; hashed with harness and problem sources.
BACKEND_FILES = ("config.py", "controller.py", "database.py", "population.py", "process_parallel.py", "prompt/sampler.py")


def admit_valid(snapshot, program, island):
    """Reject failed evaluations, including upstream exception fallback metrics."""
    score = program.metrics.get("combined_score", np.nan)
    return bool(program.metrics.get("valid") == 1.0 and np.isfinite(score) and 0 < score <= 1)


def admit_evaluated(snapshot, program, island):
    """Only explicit candidate invalidity is a normal rejection; fail closed otherwise."""
    metrics = program.metrics
    if not ({"error", "timeout"} & metrics.keys()):
        if metrics.get("valid") == 0.0 and metrics.get("combined_score") == 0.0:
            return False
        if admit_valid(snapshot, program, island):
            return True
    # The backend marks strategy exceptions and propagates them to our runner.
    raise RuntimeError("Trusted evaluator returned a timeout, error, or malformed metrics")


class PauseRequested(Exception):
    """Stop the outer campaign without consuming an uncommitted proposal."""


def generation_failures(directory):
    """Journaled calls that failed after retries for a reason other than an unusable model reply."""
    statuses = (json.loads(path.read_text()) for path in sorted(Path(directory).glob("generations/*/status.json")))
    return [status["exception_type"] for status in statuses
            if status["state"] == "error" and not status.get("model_output_fault")]


async def run_batch(launches, *, timeout):
    """Run one-proposal controllers concurrently; apply their results in launch order.

    ``launches`` lists ``(directory, launch)`` pairs; ``launch()`` returns a controller
    that has not started. Each controller chooses its island and parent, and its
    workers capture the environment, before the next is launched, so every parent
    comes from the population as it stood when the batch began. Every result
    waits for all batch parents to be selected, then for the preceding proposal
    to finish successfully. Even an immediately ready first result cannot change
    another proposal's parent; population history ignores completion order. Campaign-level
    signals, the deadline and any failure stop the whole batch; nothing in it is
    committed.
    """
    directories = [Path(directory) for directory, _ in launches]
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    interrupted = False
    tasks = []
    parents_ready = asyncio.Event()
    def pause(signum, frame):
        nonlocal interrupted
        interrupted = True
        for task in tasks:
            task.cancel()
    try:
        for _, launch in launches:
            controller = launch()
            if controller.island_selector is None:
                raise ValueError("Batched proposals need an island selector")
            chosen = []
            def select(context, choose=controller.island_selector, chosen=chosen):
                chosen.append(context.iteration)
                return choose(context)
            controller.island_selector = select
            async def gate(iteration, ahead=tasks[-1] if tasks else None, original=controller.result_gate):
                # Even an immediately completed first future must not alter the
                # population until every parent in this batch has been selected.
                await parents_ready.wait()
                if ahead is not None:
                    await asyncio.shield(ahead)
                if original is not None:
                    await original(iteration)
            controller.result_gate = gate
            tasks.append(asyncio.create_task(controller.run(iterations=1)))
            # Upstream registers its signal handlers, starts its workers and chooses the
            # parent before its first await; the batch relies on that, so verify it.
            await asyncio.sleep(0)
            if not chosen:
                if tasks[-1].done():
                    tasks[-1].result()
                raise RuntimeError("Controller yielded before choosing its parent")
        # Replace upstream's handlers with cancellation of the whole batch, so the
        # outer loop cannot mistake graceful shutdown for completed iterations.
        for sig in previous:
            signal.signal(sig, pause)
        parents_ready.set()
        done, pending = await asyncio.wait(tasks, timeout=timeout, return_when=asyncio.FIRST_EXCEPTION)
        if interrupted:
            raise PauseRequested("Campaign signal interrupted the uncommitted proposal")
        for task in tasks:
            if task in done:
                if task.cancelled():
                    raise RuntimeError("A proposal controller was cancelled")
                if task.exception() is not None:
                    raise task.exception()
        if pending:
            raise TimeoutError(f"Proposal batch exceeded its {timeout} s deadline")
        for directory in directories:
            if (directory / "FATAL.json").exists():
                raise RuntimeError("Trusted evaluator failed; no winner will be published")
            failed = generation_failures(directory)
            if failed:
                raise RuntimeError(f"LLM generation failed after retries ({', '.join(failed)}); no winner will be published")
    except PauseRequested:
        for directory in directories:
            save_json(directory / "PAUSED.json", {"reason": "User signal; retry from committed checkpoint"})
        raise
    except BaseException as error:
        for directory in directories:
            record_failure(directory / "controller_failure", error)
            if not (directory / "FATAL.json").exists():
                save_json(directory / "FATAL.json", {
                    "error": "Proposal aborted; no winner will be published",
                    "exception_type": type(error).__name__, "deadline_seconds": timeout,
                })
        raise
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


async def run_proposal(controller, directory, *, timeout):
    """One proposal: a batch of one."""
    await run_batch([(directory, lambda: controller)], timeout=timeout)


def ordered_map(function, items, workers, *, progress=None):
    """function(item) for each item, up to ``workers`` at a time; results in item order."""
    if workers == 1:
        results = []
        for item in items:
            results.append(function(item))
            if progress is not None:
                progress(len(results))
        return results
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, item) for item in items]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                if progress is not None:
                    progress(done)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
        return [future.result() for future in futures]


def currency(*, partial_refresh=False, league=False, iid=False):
    """Score-comparability sentence each problem places in its system message."""
    if iid:
        return ("Each proposal is evaluated on a fresh validation seed, assuming IID instances from the same problem distribution. "
                "Retained fitness and feedback are not re-scored. Scores are noisy estimates, not paired improvements. "
                "fitness_epoch identifies the original draw (0 for initialization); fitness_is_stale stays 0 because the objective has not changed.")
    text = ("Scores are last-known fitness and may come from different validation schedules. "
            "fitness_epoch identifies the evaluation round; fitness_is_stale=1 marks an older round. "
            "Stale programs remain eligible; score differences across rounds are not paired improvements."
            if partial_refresh else "All displayed candidates are evaluated on the current common validation schedule. Prior epoch scores are not comparable.")
    if league:
        text += " Each round also plays a newly frozen league of opponents, so fitness is relative to that round's league."
    return text


def advance_league(league, database, previous_key, key, draw_seed, *, source_status=None):
    """Crown programs scored against the closing snapshot, independent of their seeds."""
    league.observe(database.programs.values(), source_status=source_status)
    snapshot_id = league.snapshots[str(previous_key)]["snapshot_id"]
    league.crown(int(previous_key), [p for p in database.programs.values()
                 if p.metadata.get("evaluation_context", {}).get("league_snapshot_id") == snapshot_id])
    league.freeze(key, database.programs.values(), draw_seed)


def mark_score_context(database, current, calendar):
    """Draw provenance is separate from objective drift; never change stored fitness."""
    for program in database.programs.values():
        context = program.metadata["evaluation_context"]
        program.metrics["fitness_epoch"] = context["sample_index"]  # legacy public label
        changed = context.get("league_snapshot_id") != current.get("league_snapshot_id")
        if calendar.rescore_on in ("validation", "both"):
            changed |= context["seeds"] != current["seeds"]
        program.metrics["fitness_is_stale"] = float(changed)


def provenance(problem):
    backend = Path(openevolve.__file__).resolve().parent
    files = {}
    for directory, children, names in os.walk(HERE):
        children[:] = sorted(name for name in children if name not in {"__pycache__", "node_modules"})
        for name in sorted(names):
            path = Path(directory) / name
            if path.suffix in (".py", ".txt", ".mjs") or name in {"package.json", "package-lock.json"}:
                files[f"evolve_harness/{path.relative_to(HERE)}"] = path
    files.update({f"openevolve/{name}": backend / name for name in BACKEND_FILES})
    files.update(problem.source_files())
    return {key: sha256(path) for key, path in sorted(files.items())}


def sequential_island(context):
    """Visit islands round-robin using global proposal IDs, including invalid slots."""
    return (context.iteration - 1) % len(context.islands)


def make_config(seed, *, problem, generation_directory=None, usage_directory=None, session_id=None,
                llm_config=DEFAULT_CONFIG, num_islands=2, population_size=24,
                max_elites_per_island=None, refresh_elites_per_island=None, validation_mode="round", score_currency=None,
                rationale_inclusion_probability=DEFAULT_RATIONALE_INCLUSION_PROBABILITY,
                infrastructure_attempts=DEFAULT_INFRASTRUCTURE_ATTEMPTS, feedback_max_bytes=None):
    infrastructure_attempts = validate_infrastructure_attempts(infrastructure_attempts)
    feedback_max_bytes = feedback_limit(problem.feedback_max_bytes if feedback_max_bytes is None else feedback_max_bytes)
    rationale_inclusion_probability = inclusion_probability(rationale_inclusion_probability)
    if not 1 <= num_islands <= population_size:
        raise ValueError("Island count must be positive and no greater than population capacity")
    elites.validate(max_elites_per_island, refresh_elites_per_island)
    config = load_llm_config(llm_config, usage_directory=usage_directory, session_id=session_id)
    config.random_seed = seed
    config.language = "python"
    config.prompt.system_message = problem.system_message(score_currency or currency(
        partial_refresh=max_elites_per_island is not None, league=problem.league is not None, iid=validation_mode == "iid"))
    config.prompt.template_dir = str(problem.template_dir or TEMPLATES)
    config.prompt.init_sampler = partial(CompactPromptSampler, seed=seed, source_limit_bytes=problem.max_source_bytes,
                                        archive_dimensions=tuple(problem.archive_dimensions),
                                        rationale_inclusion_probability=rationale_inclusion_probability,
                                        feedback_max_bytes=feedback_max_bytes)
    config.prompt.use_template_stochasticity = False
    config.llm.update_model_params({"system_message": config.prompt.system_message})
    config.enforce_evolve_blocks = False  # the whole module may evolve; the evaluator's isolation is the boundary
    config.max_code_length = problem.max_source_bytes
    # A non-None child-task limit makes ProcessPoolExecutor use spawn on Python
    # 3.12. Forking after the parent has initialized CUDA is unsafe.
    config.max_tasks_per_child = 16
    # A dead worker or failed submission stops the campaign instead of silently consuming the slot.
    config.raise_on_iteration_failure = True
    config.evaluator.parallel_evaluations = 1
    config.evaluator.cascade_evaluation = False
    config.evaluator.use_llm_feedback = False
    # Bounded trusted-evaluation attempts plus the separate LM request attempts.
    # Each evaluation retains its original limits; no successful score is repeated.
    # run_batch independently enforces this envelope plus a cleanup buffer.
    config.evaluator.timeout = infrastructure_attempts * problem.evaluation_timeout + (config.llm.retries + 1) * config.llm.timeout
    config.evaluator.max_retries = 0
    config.database.population_size = population_size
    config.database.archive_size = num_islands * max_elites_per_island if max_elites_per_island else 12
    # Explicit bins avoid archive-size-derived resolution.
    config.database.feature_bins = dict(problem.archive_dimensions)
    config.database.num_islands = num_islands
    config.database.migration_interval = 10
    config.database.feature_dimensions = list(problem.archive_dimensions)
    config.database.embedding_model = None
    config.evolution_trace.enabled = True
    config.evolution_trace.include_code = True
    config.checkpoint_interval = 5
    if generation_directory is not None:
        record_generations(config, generation_directory)
    return config


def score_final_candidate(evaluator, code_hash, code, seeds, output):
    """Reject explicit candidate faults, retaining private diagnostics; propagate infrastructure faults."""
    try:
        metrics, details = evaluator.evaluate(code, seeds)
        candidate = Program(id=code_hash, code=code, metrics={"valid": 1.0, **metrics})
        if not admit_valid(None, candidate, None):
            raise RuntimeError("Trusted final evaluator returned malformed metrics")
    except Exception as error:
        directory = output / "final_selection" / code_hash / "failure"
        record_failure(directory, error)
        if not isinstance(error, InvalidCandidate):
            raise
        return {"code_sha256": code_hash, "valid": False, "combined_score": 0.0,
                "evaluation": None, "evaluation_attempt": getattr(error, "evaluation_attempt", None),
                "failure_stage": error.stage, "failure_record": str(directory.relative_to(output))}
    return {"code_sha256": code_hash, **metrics, "valid": True, "evaluation": details.get("evaluation"),
            "evaluation_attempt": details.get("evaluation_attempt")}


def refresh_population(database, evaluator, seeds, *, progress=None, verify_only=False,
                       refresh_limit=None, fitness_epoch=None, workers=1, evaluation_context=None, preserve_ties=False,
                       feedback_max_bytes=FEEDBACK_MAX_BYTES):
    """Refresh live fitness without re-adding programs or resetting island state.

    Use the pinned database's scoring/index helpers, not add(): add() is an
    evolutionary admission operation that can evict programs and change islands.
    Stage all evaluations first so a failure cannot leave mixed-schedule fitness.
    ``workers`` evaluations run at a time; results apply in slate order.
    """
    refreshed, feedback = {}, {}
    selected = elites.slate(database, refresh_limit, preserve_ties=preserve_ties)
    def evaluation_seeds(program):
        return tuple(program.metadata.get("validation_seeds", seeds)) if verify_only else tuple(seeds)
    def evaluation_key(program):
        return (digest(program.code), evaluation_seeds(program)) if verify_only else digest(program.code)
    unique = {}
    for program in selected:
        unique.setdefault(evaluation_key(program), program)
    def score(program):
        metrics, details = evaluator.evaluate(program.code, evaluation_seeds(program))
        candidate = Program(id=program.id, code=program.code, metrics={**metrics, "valid": 1.0})
        if not admit_valid(None, candidate, None):
            raise RuntimeError("Invalid refreshed fitness; population was not updated")
        return candidate.metrics, feedback_artifacts(details, max_bytes=feedback_max_bytes)
    report = None if progress is None else (lambda done: progress(done, len(unique)))
    for key, (metrics, artifacts) in zip(unique, ordered_map(score, unique.values(), workers, progress=report)):
        refreshed[key], feedback[key] = metrics, artifacts
    for program in selected:
        if verify_only and any(program.metrics.get(k) != v for k, v in refreshed[evaluation_key(program)].items()):
            raise RuntimeError("Continuation verification changed stored fitness; refusing mixed implementation scores")
    if verify_only:
        return  # preserve all saved indexes, scaling history, artifacts and lineage
    for program in database.programs.values():
        # Historical feedback remains in the preceding epoch's snapshots/traces,
        # not in the new epoch's prompt context; refreshed programs get this round's.
        current = feedback.get(digest(program.code))
        if digest(program.code) in refreshed:
            program.metrics = refreshed[digest(program.code)].copy()
            program.metadata["validation_seeds"] = list(seeds)
            if evaluation_context is not None:
                program.metadata["evaluation_context"] = dict(evaluation_context)
        program.artifacts_json = json.dumps(current) if current else None
        program.artifact_dir = None
        program.prompts = None
    if fitness_epoch is not None:
        elites.mark_currency(database, seeds, fitness_epoch)
    for program in database.programs.values():
        parent = database.programs.get(program.parent_id)
        if parent is None:
            program.metadata.pop("parent_metrics", None)
        else:
            program.metadata["parent_metrics"] = parent.metrics.copy()
    database.prompts_by_program = None

    rebuild_population_indexes(database, preserve_ties=preserve_ties)


def refresh_rated_population(rating, database, evaluator, problem, settings, opponents, context, attempts, *,
                             refresh_limit, maximum, workers, preserve_ties):
    """Play the configured retained slate against a frozen pool, then refit once."""
    selected = [source(program.code) for program in elites.slate(database, refresh_limit, preserve_ties=preserve_ties)]
    jobs = game_jobs(product(selected, opponents), cases_for(problem, settings, context["seeds"]), rating.protocol_id,
                     problem=problem, settings=settings)
    bundle, _ = play_groups(group_pairs(jobs), evaluator, {**context, "phase": "rating_frozen_refresh"},
                            attempts, ordered_map, workers, cache=rating.games)
    if any(metrics.get("valid", 1.0) != 1.0 for row in bundle["games"] for metrics in row["player_metrics"]):
        raise RuntimeError("Previously accepted frozen-pool source became structurally invalid")
    if bundle["games"]:
        rating.ingest(bundle, context)
    rating.update_population(database, rebuild_population_indexes, maximum, preserve_ties)


def rebuild_population_indexes(database, *, preserve_ties=False):
    """Reindex existing metrics without playing games or re-admitting programs."""
    incumbents = set(database.archive)
    # Program objects, islands, scaling history and migration counters survive.
    database.archive.clear()
    database.best_program_id = None
    database.island_best_programs = [None for _ in database.islands]
    database.island_feature_maps = [{} for _ in database.islands]
    ordered = sorted(database.programs.values(), key=lambda p: p.id)
    cells = {p.id: database._feature_coords_to_key(database._calculate_feature_coords(p)) for p in ordered}
    archive_order = sorted(ordered, key=lambda p: p.id not in incumbents) if preserve_ties else ordered
    for program in archive_order:
        database._update_archive(program)
    for program in ordered:
        database._update_best_program(program)
    for island, members in enumerate(database.islands):
        grid = database.island_feature_maps[island]
        for program_id in sorted(members):
            program = database.programs[program_id]
            cell = cells[program_id]
            if cell not in grid or database._is_better(program, database.programs[grid[cell]]):
                grid[cell] = program_id
            database._update_island_best_program(program, island)


async def search(args):
    # Reserve exclusively BEFORE the failure/finally handlers: an attempted
    # duplicate launch must never rewrite an existing run's status/accounting.
    in_place = getattr(args, "resume_in_place", False)
    if in_place and (not getattr(args, "resume_from", None) or args.output.resolve() != args.resume_from.resolve()):
        raise ValueError("In-place resume requires --output to equal --resume-from")
    if args.run and not in_place:
        args.output.resolve().mkdir(parents=True, exist_ok=False)
    try:
        lock = resume.continuation_lock(args.resume_from) if args.run and getattr(args, "resume_from", None) else nullcontext()
        with lock:
            return await _search(args)
    except PauseRequested as error:
        path = args.output.resolve() / "status.json"
        status = json.loads(path.read_text())
        pointer = json.loads((args.output / "checkpoint.json").read_text())
        state = json.loads((args.output / pointer["directory"] / "state.json").read_text())
        save_json(path, {**status, "stage": "paused", "completed_proposals": state["completed_proposals"], "reason": str(error)})
    except BaseException as error:
        status_path = args.output.resolve() / "status.json"
        if args.run and status_path.exists():
            status = json.loads(status_path.read_text())
            save_json(status_path, {**status, "stage": "failed", "failed_stage": status["stage"],
                                    "exception_type": type(error).__name__})
        raise
    finally:
        if args.run and (args.output.resolve() / "manifest.json").exists():
            write_usage_summary(args.output.resolve())


async def _search(args):
    problem = copy(load_problem(args.problem))
    parent = resume.inherit_settings(args) if getattr(args, "resume_from", None) else None
    settings = dict(getattr(args, "problem_settings", {}))
    requested_feedback_limit = getattr(args, "feedback_max_bytes", None)
    feedback_max_bytes = feedback_limit(problem.feedback_max_bytes if requested_feedback_limit is None else requested_feedback_limit)
    problem.feedback_max_bytes = feedback_max_bytes
    infrastructure_attempts = validate_infrastructure_attempts(getattr(
        args, "infrastructure_attempts", DEFAULT_INFRASTRUCTURE_ATTEMPTS))
    problem.check_settings(settings)
    rationale_probability = inclusion_probability(getattr(
        args, "rationale_inclusion_probability", DEFAULT_RATIONALE_INCLUSION_PROBABILITY))
    prompt_options = {"rationale_inclusion_probability": rationale_probability,
                      "feedback_max_bytes": feedback_max_bytes}
    database_options = {"num_islands": getattr(args, "num_islands", 2),
                        "population_size": getattr(args, "population_size", 24)}
    parallel = getattr(args, "parallel_proposals", 1)
    if not 1 <= parallel <= database_options["num_islands"]:
        raise ValueError("Parallel proposals must be between 1 and the island count")
    components = league_components.resolve(args)
    explicit = set(getattr(args, "explicit_options", ()))
    if problem.league is None and (components != league_components.LeagueComponents()
                                  or explicit & {"--league-schedule", "--league-score"}):
        raise ValueError("League components require a league problem")
    island_options = None
    reference_code = None
    if components.needs_pairs:
        if problem.league is None or not problem.supports_rating_league:
            raise ValueError("Rating scores/round-robin selection require canonical pair-result support")
        try:
            from evolve_harness import rating_scoring, league_selection
        except ModuleNotFoundError as error:
            if error.name.startswith("scipy"):
                raise ValueError("Install the optional rating extra: uv sync --extra dev --extra rating") from error
            raise
        if not np.isfinite(args.rating_prior_sigma) or args.rating_prior_sigma <= 0:
            raise ValueError("rating_prior_sigma must be finite and positive")
    elif "--rating-prior-sigma" in explicit:
        raise ValueError("rating_prior_sigma requires rating scores or round-robin selection")
    if components.schedule == "island":
        from evolve_harness import rating_league
        island_options = rating_league.IslandSettings(args.rating_top_k, args.rating_history)
        if getattr(args, "rescore_on", None) not in (None, "none") or getattr(args, "refresh_elites_per_island", None) is not None:
            raise ValueError("Island tournaments own retained play; --rescore-on must be none and partial refresh is unsupported")
    elif explicit & {"--rating-top-k", "--rating-history", "--no-rating-history"}:
        raise ValueError("Top-K/history controls require the island schedule")
    if components.final_selection == "round-robin":
        reference_code = problem.rating_reference(settings)
        if reference_code is not None and (not isinstance(reference_code, str) or not reference_code):
            raise ValueError("rating_reference must return actual source code or None")
        if problem.reference_score is not None and reference_code is None:
            raise ValueError("Round-robin selection needs an actual rating_reference instead of a numeric reference_score")
    calendar = schedule.resolve(args, league=problem.league is not None)
    if island_options is not None:
        calendar = replace(calendar, rescore_on="none")
    validation_mode = calendar.legacy_mode or "explicit"
    preserve_ties = calendar.archive_ties == "incumbent"
    maximum = getattr(args, "max_elites_per_island", None)
    refresh_limit = getattr(args, "refresh_elites_per_island", None)
    if island_options is not None and maximum is None:
        maximum = max(1, (12 + database_options["num_islands"] - 1) // database_options["num_islands"])
    elites.validate(maximum, refresh_limit)
    if maximum is not None:
        refresh_limit = None if calendar.rescore_on == "none" else (refresh_limit or maximum)
        database_options.update(max_elites_per_island=maximum, refresh_elites_per_island=refresh_limit)
    population_strategy = elites.strategy(admit_evaluated, maximum, strict_improvement=preserve_ties)
    in_place = getattr(args, "resume_in_place", False)
    llm_config = Path(getattr(args, "llm_config", DEFAULT_CONFIG)).resolve()
    # Validate without constructing clients, resolving credentials, or sending requests.
    selected = load_llm_config(llm_config)
    initial_from = getattr(args, "initial_from", None)
    initialization = (f"Reused valid initialization from {Path(initial_from).resolve()}; re-scored, no inference"
                      if initial_from else "LM-generated from the problem API; no seed program")
    evaluation_seeds = calendar.search_seeds()
    final_seeds = schedule.final_seeds(getattr(args, "final_repetitions", 3))
    if set(evaluation_seeds) & set(final_seeds):
        raise ValueError("Search and final-selection seeds must be disjoint")
    league_settings = bootstrap = None
    if problem.league is not None:
        league_settings = LeagueSettings(**{field.name: getattr(args, f"league_{field.name}") for field in fields(LeagueSettings)})
        bootstrap = problem.bootstrap_opponents(settings)
    common = {"problem": args.problem, "problem_settings": settings,
              "problem_description": problem.describe(settings, evaluation_seeds + final_seeds),
              **({"execution_protocol": problem.execution_protocol(settings)} if problem.execution_protocol(settings) else {}),
              "final_selection_seeds": final_seeds, "evaluation_schedule": calendar.to_dict(),
              "validation_mode": validation_mode, "parallel_proposals": parallel,
              **({"rotation_seeds": schedule.rotation_seeds(calendar.legacy_epochs),
                  "iterations_per_epoch": calendar.legacy_width} if calendar.legacy_mode else {}),
              **({"proposal_seeds": [calendar.context(i)["seeds"][0] for i in range(1, calendar.iterations + 1)],
                  "validation_seed_interval": calendar.validation_seed_interval} if validation_mode != "round" else {}),
              **database_options, **prompt_options,
              "evolution_proposals": calendar.iterations,
              "initialization": initialization, "initialization_attempts": args.initialization_attempts,
              "infrastructure_attempts": infrastructure_attempts,
              "max_source_bytes": problem.max_source_bytes, "archive_dimensions": problem.archive_dimensions,
              "reference_score": problem.reference_score, "reference_label": problem.reference_label,
              "llm_config": str(llm_config), "llm_models": [model.name for model in selected.llm.models],
              **describe_llm_config(selected)}
    if league_settings is not None:
        common["league"] = {**asdict(league_settings), "bootstrap_sha256": [digest(code) for code in bootstrap],
                            "membership": "Island-agnostic: recent champions, seeded older-champion and population draws",
                            "selection": "Highest final-seed score against the final frozen league"}
    if league_settings is not None:
        common.update(league_mode=getattr(args, "league_mode", "frozen"), league_components=asdict(components))
        if island_options is not None:
            common["league"]["membership"] = "Local elites, cross-island top-K, and rated historical/population opponents"
        if components.final_selection == "round-robin":
            common["league"]["selection"] = "Fresh held-back round-robin; no search-game or rating carryover"
    if components.needs_pairs:
        common["rating"] = {"prior_sigma": args.rating_prior_sigma,
                            **(asdict(island_options) if island_options is not None else {}),
                            "execution_protocol": problem.rating_protocol(settings),
                            "reference_sha256": digest(reference_code) if reference_code is not None else None,
                            "game_budget": league_components.preview(problem, settings, calendar, components, league_settings,
                                islands=database_options["num_islands"], maximum=maximum,
                                population_size=database_options["population_size"], retain=args.retain,
                                top_k=args.rating_top_k, history=args.rating_history, final_seeds=final_seeds,
                                reference=reference_code is not None)}
    preview = {"mode": "dry-run; no model inference or API calls", **common}
    output = args.output.resolve()
    # A continuation is the same logical campaign, not an independent search.
    session_id = parent["session_id"] if parent else f"{problem.name}-{uuid.uuid4().hex}"
    manifest = {**common, "session_id": session_id, "shortlist_per_epoch": args.retain,
                "rotation": "Re-score every surviving program; preserve IDs, lineage, islands and counters",
                "scheduling": "Strictly sequential: select next parent only after the prior evaluation/population update; round-robin islands"
                if parallel == 1 else
                f"Batches of up to {parallel} proposals on distinct islands, round-robin: parents chosen from the population "
                f"at batch start, results applied in proposal order; refresh and final selection evaluate {parallel} at a time",
                "llm_config_sha256": sha256(llm_config),
                "problem_provenance": problem.provenance(settings), "code_provenance": provenance(problem),
                "versions": {name: importlib.metadata.version(name) for name in ("openevolve", "numpy", "openai")}}
    if maximum is not None:
        manifest.update(rotation="Refresh capped top last-known elites per island; unrefreshed fitness remains eligible and explicitly stale",
                        final_candidate_policy="Top max_elites_per_island distinct sources per island at finish; no epoch-shortlist extras")
    if validation_mode == "iid":
        manifest["rotation"] = "Fresh validation seed per proposal; retained scores and feedback unchanged under the IID assumption; no re-scoring"
        manifest["archive_replacement"] = "Strictly higher stored score replaces the worst distinct elite on that island; ties keep incumbents" if maximum else "Default MAP-Elites cell/archive policy"
        manifest["scheduling"] += "; independent validation draws within a batch; budget epoch boundaries do not split IID batches"
    elif validation_mode == "explicit":
        manifest["rotation"] = f"Validation seeds change every {calendar.validation_seed_interval} proposals; rescore on {calendar.rescore_on}"
        manifest["archive_replacement"] = f"Per-island measured-score elites; ties: {calendar.archive_ties}"
    if components.score == "rating":
        manifest["rotation"] = ("Local round-robins then cross-island stages; refit all live fitness after new games"
                                if island_options is not None else
                                f"Frozen opponents; refit after new games; retained evaluations on {calendar.rescore_on}")
        manifest["archive_replacement"] = (f"Per-island fitted-score elites; ties: {calendar.archive_ties}" if maximum is not None
                                           else "Global fitted-score archive; default population/diversity rules")
    if components.needs_pairs:
        manifest["versions"]["scipy"] = importlib.metadata.version("scipy")
    restored = None
    if parent is not None:
        restored = resume.prepare(args.resume_from, manifest, getattr(args, "accept_code_change", []),
                                  checkpoint=getattr(args, "resume_checkpoint", None),
                                  accept_protocol_change=getattr(args, "accept_protocol_change", False))
        manifest["continuation"] = restored["lineage"]
        manifest["initialization"] = "Continuation of the original initialization; no new seed"
        preview["continuation"] = restored["lineage"]
    if not args.run:
        print(json.dumps(preview, indent=2))
        return
    with resume.active_run(output):
        (output / USAGE_DIRECTORY).mkdir(exist_ok=in_place)
        active_manifest = resume.publish_manifest(output, manifest, restored, in_place=in_place)
        if (output / "pause_requested.json").exists():
            target = active_manifest.parent / "source" / "pause_requested.json"
            target.parent.mkdir(exist_ok=True)
            (output / "pause_requested.json").rename(target)
        completed = restored["completed_proposals"] if restored else 0
        save_json(output / "status.json", {"stage": "resuming" if restored else "initializing",
                                          "completed_proposals": completed})
        if restored:
            resume.inherit_accounting(restored, output)
            write_usage_summary(output)
        evidence_directory = active_manifest.parent / "evidence"
        attempt_directory = active_manifest.parent / "evaluation_attempts"
        evaluator = problem.make_evaluator(settings, evidence_directory)
        league = islands = rating = None
        if components.needs_pairs:
            protocol_id = identity({"problem": args.problem, "settings": settings,
                                    "provenance": manifest["problem_provenance"],
                                    "execution_protocol": manifest["rating"]["execution_protocol"]})
        if components.score == "rating":
            if not callable(getattr(evaluator, "play_pairs", None)):
                raise ValueError("Rating evaluator must implement play_pairs(jobs, context)")
            rating = rating_scoring.RatingScorer(args.rating_prior_sigma, protocol_id,
                                                 restored["rating"] if restored else None)
        if island_options is not None:
            islands = rating_league.RatingLeague(island_options, league_settings, bootstrap,
                                                  restored["league"] if restored else None)
        elif league_settings is not None:
            league = League(league_settings, bootstrap, restored["league"] if restored else None)
            league.freeze(0, (), schedule.ROTATION_SEED_BASE)
        if restored:
            resume.inherit_evidence(restored, evaluator)
            resume.inherit_attempts(restored, attempt_directory)

        def bind_context(context, *, bind_opponents=True):
            context = {**context, "problem": args.problem, "manifest_sha256": sha256(active_manifest)}
            if league is not None and bind_opponents:
                snapshot = league.snapshots[context["league_key"]]
                context.update(league_snapshot_id=snapshot["snapshot_id"],
                               opponent_sha256=[entry["source_sha256"] for entry in snapshot["entries"]])
            if components.needs_pairs:
                context["infrastructure_attempts"] = infrastructure_attempts
            if rating is not None:
                context.update(rating_revision=rating.revision, rating_pool_id=identity(rating.pool))
            return context

        def recorded(phase, context, base=None, *, bind_opponents=True):
            base = evaluator if base is None else base
            if league is not None and bind_opponents:
                base = LeagueEvaluator(base, league, context["league_key"])
            return RecordedEvaluator(base, attempt_directory, phase, context, max_attempts=infrastructure_attempts)

        initial_context = bind_context(calendar.context(0))
        active_context = initial_context
        initial_evaluator = evaluator
        if rating is not None and not restored:
            opponents = (league.opponents(initial_context["league_key"]) if league is not None else
                         islands.opponents(rating, None, 0, maximum, preserve_ties=preserve_ties))
            initial_evaluator = rating.entry(evaluator, problem, settings, initial_context, opponents)
        options = dict(problem=problem, llm_config=llm_config, session_id=session_id,
                       score_currency=rating_scoring.CURRENCY if rating is not None else calendar.currency(),
                       infrastructure_attempts=infrastructure_attempts,
                       **database_options, **prompt_options)
        initial_path = output / "initialization/initial_policy.py"
        if restored:
            initial_code = restored["initial_code"]
            initial_path.parent.mkdir(exist_ok=in_place)
            if initial_path.exists():
                if initial_path.read_text() != initial_code:
                    raise ValueError("Existing initialization differs from restored policy")
            else:
                initial_path.write_text(initial_code)
            shortlist = restored["shortlist"]
            database = resume.load_database(restored, make_config(42, **options), admit_evaluated,
                                            population_strategy=population_strategy)
            active_context = restored.get("evaluation_context")
            if active_context is None:  # Legacy checkpoint upgrade; only legacy leagues encoded their key in seeds.
                seed = restored["validation_seed"]
                active_context = bind_context({**calendar.context(min(completed, calendar.iterations)),
                    "seeds": [seed], "sample_index": schedule.round_of([seed]),
                    "league_key": str(schedule.round_of([seed])) if league else None})
            for program in database.programs.values():
                if "evaluation_context" not in program.metadata:
                    seeds = program.metadata.get("validation_seeds", active_context["seeds"])
                    context = {**active_context, "seeds": seeds, "sample_index": schedule.round_of(seeds)}
                    if league:
                        context["league_key"] = str(schedule.round_of(seeds))
                    program.metadata["evaluation_context"] = bind_context(context)
            # A legacy checkpoint at a round end may precede shortlist publication.
            if (calendar.legacy_mode == "round" and completed and calendar.group_finished(completed)
                    and active_context["seeds"] == calendar.context(completed)["seeds"]):
                resume.shortlist_programs(shortlist, database.programs.values(), args.retain, admit_valid)
        elif initial_from:
            initial_code, initial_metrics, initial_metadata, initial_artifacts = reuse_initialization(
                initial_from, recorded("initialization_reuse", initial_context, initial_evaluator, bind_opponents=rating is None),
                output / "initialization", initial_context["seeds"], feedback_max_bytes=feedback_max_bytes)
            shortlist = {digest(initial_code): initial_code}
            database = None
        else:
            initial_code, initial_metrics, initial_metadata, initial_artifacts = await initialize(
                make_config(42, usage_directory=output / USAGE_DIRECTORY, **options),
                recorded("initialization", initial_context, initial_evaluator, bind_opponents=rating is None),
                output / "initialization", initial_context["seeds"],
                problem=problem, max_attempts=args.initialization_attempts, feedback_max_bytes=feedback_max_bytes,
            )
            write_usage_summary(output)
            shortlist = {digest(initial_code): initial_code}
            database = None

        if rating is not None and not restored:
            rating.ingest(initial_evaluator.last_result, initial_context,
                          pool=[item["source_sha256"] for item in opponents] if league is not None else None)
            initial_metrics = rating.program_metrics(initial_code)
            database = ProgramDatabase(make_config(42, **options).database, population_strategy=population_strategy)
            seed_program = Program(id=str(uuid.uuid4()), code=initial_code, metrics=initial_metrics,
                                   metadata=initial_metadata, artifacts_json=json.dumps(initial_artifacts) if initial_artifacts else None)
            rating.update_program(seed_program)
            database.add(seed_program)
            active_context = bind_context(initial_context)

        def checkpoint():
            health = league if league is not None else islands.history if islands is not None else None
            if health is not None:
                health.observe(database.programs.values(), source_status=rating.source_status() if rating is not None else None)
            resume.save_checkpoint(output, database, shortlist, initial_code, completed, active_context["seeds"][0],
                                   manifest_file=active_manifest, league=league or islands, rating=rating,
                                   evaluation_context=active_context)

        def checkpoint_and_pause():
            if database is not None and (output / "pause_requested.json").exists():
                checkpoint()
                raise PauseRequested("Cooperative pause at a completed proposal boundary")

        def snapshot(path):
            if path.exists():
                path = active_manifest.parent / "snapshots" / path.relative_to(output)
            database.save(str(path), iteration=database.last_iteration)

        if rating is not None:
            checkpoint()
        visited_groups = set()
        while completed < calendar.iterations:
            checkpoint_and_pause()
            iterations = calendar.batch(completed + 1, parallel)
            group = calendar.group(iterations[0])
            directory = output / f"epoch_{group}"  # compatibility artifact label, not an execution loop
            directory.mkdir(exist_ok=True)
            next_context = calendar.context(iterations[0])
            if league is not None:
                key = next_context["league_key"]
                if key not in league.snapshots:
                    advance_league(league, database, active_context["league_key"], key,
                                   schedule.ROTATION_SEED_BASE + int(key),
                                   source_status=rating.source_status() if rating is not None else None)
                league_file = league.publish(output / "league", key)
            next_context = bind_context(next_context)
            if rating is not None:
                if islands is not None and next_context["league_key"] != active_context["league_key"]:
                    save_json(output / "status.json", {"stage": "rating_refresh", "completed_proposals": completed})
                    islands.refresh(rating, database, evaluator, problem, settings, next_context, attempt_directory,
                                    maximum=maximum, workers=parallel, ordered_map=ordered_map,
                                    rebuild=rebuild_population_indexes, preserve_ties=preserve_ties)
                if league is not None:
                    opponents = league.opponents(next_context["league_key"])
                    rating.set_pool(item["source_sha256"] for item in opponents)
                    if calendar.needs_rescore(active_context, next_context):
                        save_json(output / "status.json", {"stage": "rating_refresh", "completed_proposals": completed})
                        refresh_rated_population(rating, database, evaluator, problem, settings, opponents,
                                                 next_context, attempt_directory, refresh_limit=refresh_limit,
                                                 maximum=maximum, workers=parallel, preserve_ties=preserve_ties)
                    else:
                        rating.update_population(database, rebuild_population_indexes, maximum, preserve_ties)
                next_context = bind_context(next_context)
                rating_snapshot = rating.publish(active_manifest.parent / "rating" / "snapshots")
            proposals = []
            for iteration in iterations:
                proposal = directory / f"proposal_{iteration:03d}"
                if proposal.exists():
                    proposal = proposal / "retries" / uuid.uuid4().hex
                context = proposal / "context.json"
                conditions = bind_context(calendar.context(iteration))
                rating_reference = None
                if rating is not None:
                    opponents = (league.opponents(conditions["league_key"]) if league is not None else
                                 islands.opponents(rating, database, (iteration - 1) % database_options["num_islands"],
                                                   maximum, preserve_ties=preserve_ties))
                    rating_reference = {**rating_snapshot, "opponents": [item["source_sha256"] for item in opponents]}
                    conditions["opponent_sha256"] = rating_reference["opponents"]
                save_json(context, {"problem": args.problem, "settings": settings,
                                    "provenance": manifest["problem_provenance"],
                                    "execution_protocol": manifest.get("execution_protocol", {}),
                                    "seeds": conditions["seeds"], "evidence": str(evidence_directory),
                                    "evaluation_context": conditions, "evaluation_attempts": str(attempt_directory),
                                    "fitness_epoch": conditions["sample_index"],
                                    "infrastructure_attempts": infrastructure_attempts,
                                    "feedback_max_bytes": feedback_max_bytes,
                                    **({"rating": rating_reference} if rating_reference is not None else {}),
                                    **({"league": {"file": str(league_file), "sha256": sha256(league_file)}}
                                       if league is not None else {})})
                proposals.append((iteration, proposal, context))

            def build(iteration, proposal, context):
                os.environ[CONTEXT_ENV] = str(context)
                config = make_config(42 + iteration, generation_directory=proposal / "generations",
                                     usage_directory=output / USAGE_DIRECTORY, **options)
                return OpenEvolve(str(initial_path), str(HERE / "evaluator.py"), config,
                                  output_dir=str(proposal), population_strategy=population_strategy,
                                  island_selector=sequential_island)

            def finalize_result(iteration, child, artifacts):
                if rating is not None:
                    rating.prepare_child(iteration, child, artifacts, database=database, attempts=attempt_directory,
                                         rebuild=rebuild_population_indexes, maximum=maximum, preserve_ties=preserve_ties)
                health = league if league is not None else islands.history
                # Observe before add() can reject/evict this source. Frozen
                # snapshots stay unchanged; subsequent snapshots use this health.
                health.observe((child,), iteration=iteration)
                if rating is not None:
                    health.observe(source_status=rating.source_status())

            def launch(iteration, proposal, context, controller=None):
                controller = build(iteration, proposal, context) if controller is None else controller
                os.environ[CONTEXT_ENV] = str(context)
                controller.database = controller.evaluator.database = database
                if league is not None or islands is not None:
                    controller.result_finalizer = finalize_result
                database.novelty_llm = controller.llm_ensemble
                database.last_iteration = iteration  # upstream starts at this ID
                return controller

            with controller_logs():
                first = build(*proposals[0])
                if database is None:
                    database = first.database
                    database.add(Program(id=str(uuid.uuid4()), code=initial_code,
                                         metrics={**initial_metrics, "valid": 1.0},
                                         metadata={**initial_metadata, "validation_seeds": initial_context["seeds"],
                                                   "evaluation_context": initial_context},
                                         artifacts_json=json.dumps(initial_artifacts) if initial_artifacts else None))
                    checkpoint()
                if rating is None and calendar.needs_rescore(active_context, next_context):
                    def report_refresh(done, total):
                        save_json(output / "status.json", {"stage": "refreshing", "completed_proposals": completed,
                                  "refresh_completed": done, "refresh_total": total})
                    report_refresh(0, len({digest(p.code) for p in elites.slate(database, refresh_limit,
                                                                             preserve_ties=preserve_ties)}))
                    refresh_population(database, recorded("refresh", next_context), next_context["seeds"],
                                       progress=report_refresh, refresh_limit=refresh_limit, workers=parallel,
                                       evaluation_context=next_context, preserve_ties=preserve_ties,
                                       feedback_max_bytes=feedback_max_bytes)
                active_context = next_context
                if rating is None:
                    mark_score_context(database, active_context, calendar)
                if maximum is not None:
                    elites.rebuild_archive(database, maximum, preserve_ties=preserve_ties)
                if group not in visited_groups:
                    snapshot(directory / "population_start")
                    visited_groups.add(group)
                checkpoint()
                checkpoint_and_pause()
                save_json(output / "status.json", {"stage": "evolving", "epoch": group,
                          "iteration": iterations[0], "completed_proposals": completed,
                          **({"batch_iterations": iterations} if parallel > 1 else {})})
                launches = [(proposal, partial(launch, iteration, proposal, context))
                            for iteration, proposal, context in proposals]
                launches[0] = (proposals[0][1], partial(launch, *proposals[0], controller=first))
                await run_batch(launches, timeout=first.config.evaluator.timeout + 30)
                for program in database.programs.values():
                    if "evaluation_context" not in program.metadata:
                        # Migration copies carry this private metric even before the end-of-batch checkpoint.
                        conditions = bind_context(calendar.context(int(program.metrics["evaluation_iteration"])))
                        program.metadata.update(evaluation_context=conditions, validation_seeds=conditions["seeds"])
                active_context = bind_context(calendar.context(iterations[-1]))
                if rating is None:
                    mark_score_context(database, active_context, calendar)
                else:
                    rating.update_population(database, rebuild_population_indexes, maximum, preserve_ties)
                if maximum is not None:
                    elites.rebuild_archive(database, maximum, preserve_ties=preserve_ties)
                write_usage_summary(output)
                database.last_iteration = completed = iterations[-1]
            if calendar.group_finished(completed):
                snapshot(directory / "population_end")
                if maximum is None:
                    resume.shortlist_programs(shortlist, database.programs.values(), args.retain, admit_valid)
            checkpoint()
        # Final comparison is on a broader common schedule, never the final test.
        save_json(output / "status.json", {"stage": "final_inner_selection",
                  "completed_proposals": calendar.iterations})
        checkpoint_and_pause()
        if maximum is not None:
            shortlist = elites.final_sources(database, maximum, preserve_ties=preserve_ties)
        final_context = bind_context({"seeds": final_seeds, "league_key": FINAL if problem.league else None},
                                     bind_opponents=False)
        # Final selection receives provenance, not the search scorer's pool/revision.
        for name in ("rating_revision", "rating_pool_id"):
            final_context.pop(name, None)
        final_evaluator = problem.make_final_evaluator(settings, evidence_directory)
        if final_evaluator is None:
            final_evaluator = evaluator
        elif restored:
            resume.inherit_evidence(restored, final_evaluator)
        if components.final_selection == "round-robin":
            if not callable(getattr(final_evaluator, "play_pairs", None)):
                raise ValueError("Round-robin final evaluator must implement play_pairs(jobs, context)")
            final_context.update(sample_index=-1, proposal_index=calendar.iterations)
            selection = league_selection.round_robin(shortlist, final_evaluator, problem, settings, final_seeds, output,
                            attempt_directory, final_context, bootstrap=bootstrap, prior_sigma=args.rating_prior_sigma,
                            protocol_id=protocol_id, workers=parallel, ordered_map=ordered_map, reference_code=reference_code)
            save_json(output / "selection.json", {**selection, "manifest_sha256": sha256(active_manifest),
                      "manifest_file": str(active_manifest.relative_to(output))})
            save_json(output / "status.json", {"stage": "complete", "completed_proposals": calendar.iterations,
                      "selection": selection["kind"], "outer_evaluated": False})
            print(f"Frozen selection: {selection['kind']}; final test NOT evaluated. Artifacts: {output}")
            return
        league_record = {}
        final_pool = league
        if league is not None:
            advance_league(league, database, active_context["league_key"], FINAL, final_seeds[0],
                           source_status=rating.source_status() if rating is not None else None)
        elif islands is not None:
            # Native selection uses the standard champion/population pool even
            # after island search. Crown the closing population at a new boundary.
            final_pool = League(league_settings, bootstrap, islands.history.state())
            final_pool.crown(int(active_context["league_key"]) + 1, database.programs.values(),
                             source_status=rating.source_status())
            final_pool.freeze(FINAL, database.programs.values(), final_seeds[0])
        if final_pool is not None:
            final_league = final_pool.publish(output / "league", FINAL)
            save_json(output / "league" / "state.json", final_pool.state())
            league_record = {"league": {"file": str(final_league.relative_to(output)), "sha256": sha256(final_league),
                                        "snapshot_id": final_pool.snapshots[FINAL]["snapshot_id"]}}
            final_context.update(league_snapshot_id=final_pool.snapshots[FINAL]["snapshot_id"],
                                 opponent_sha256=[item["source_sha256"] for item in final_pool.opponents(FINAL)])
            final_evaluator = LeagueEvaluator(final_evaluator, final_pool, FINAL)
        final_evaluator = recorded("final_selection", final_context, final_evaluator, bind_opponents=False)

        def final_score(item):
            code_hash, code = item
            if parallel == 1:
                checkpoint_and_pause()
            return score_final_candidate(final_evaluator, code_hash, code, final_seeds, output)
        results = ordered_map(final_score, list(shortlist.items()), parallel)
        results.sort(key=lambda row: row["combined_score"], reverse=True)
        winner = next((row for row in results if row["valid"]), None)
        reference = problem.reference_score
        kind = ("candidate" if winner is not None and (reference is None or winner["combined_score"] > reference)
                else "reference" if reference is not None else "none")
        if kind == "candidate":
            (output / "selected_policy.py").write_text(shortlist[winner["code_sha256"]])
        else:
            (output / "selected_policy.py").unlink(missing_ok=True)
        save_json(output / "selection.json", {
            "kind": kind, "code_sha256": winner["code_sha256"] if kind == "candidate" else None,
            "combined_score": winner["combined_score"] if kind == "candidate" else reference,
            "reference_label": problem.reference_label,
            "candidates": results, "manifest_sha256": sha256(active_manifest),
            "manifest_file": str(active_manifest.relative_to(output)),
            "outer_evaluated": False, "final_selection": "native", **league_record,
        })
        save_json(output / "status.json", {"stage": "complete",
                  "completed_proposals": calendar.iterations,
                  "selection": kind, "outer_evaluated": False})
        print(f"Frozen selection: {kind}; final test NOT evaluated. Artifacts: {output}")


def assess(output):
    """Separate, one-time final assessment, never injected into search context."""
    output = output.resolve()
    selection = json.loads((output / "selection.json").read_text())
    if selection["kind"] == "none":
        raise ValueError("No valid candidate or reference was selected; final assessment is unavailable")
    active_manifest = resume.manifest_path(output)
    manifest = json.loads(active_manifest.read_text())
    problem = load_problem(manifest["problem"])
    if selection["manifest_sha256"] != sha256(active_manifest):
        raise ValueError("Frozen manifest changed")
    assessment_provenance = provenance(problem)
    source_changes = {key: {"previous": manifest["code_provenance"].get(key), "current": assessment_provenance.get(key)}
                      for key in sorted(manifest["code_provenance"].keys() | assessment_provenance.keys())
                      if manifest["code_provenance"].get(key) != assessment_provenance.get(key)}
    if sha256(Path(manifest["llm_config"])) != manifest["llm_config_sha256"]:
        raise ValueError("Frozen LLM configuration changed")
    resume.verify_lineage(manifest)
    if problem.provenance(manifest["problem_settings"]) != manifest["problem_provenance"]:
        raise ValueError("Problem data/environment changed since selection")
    if problem.execution_protocol(manifest["problem_settings"]) != manifest.get("execution_protocol", {}):
        raise ValueError("Problem execution protocol changed since selection")
    # Exclusive marker prevents repeated final feedback being mistaken for a fresh test.
    marker = output / "outer_assessment_started.json"
    assessment_context = {"selection_sha256": sha256(output / "selection.json"),
                          "code_provenance": assessment_provenance, "changed_implementation": source_changes}
    with marker.open("x") as handle:
        json.dump(assessment_context, handle)
    code = None
    if selection["kind"] == "candidate":
        code = (output / "selected_policy.py").read_text()
        if digest(code) != selection["code_sha256"]:
            raise ValueError("Frozen policy changed")
    elif "rating" in selection and selection["kind"] == "reference":
        rating_file = output / selection["rating"]["file"]
        if sha256(rating_file) != selection["rating"]["sha256"]:
            raise ValueError("Frozen final rating evidence changed")
        reference_hash = selection["reference_source_sha256"]
        code = json.loads(rating_file.read_text())["sources"][reference_hash]
        if digest(code) != reference_hash:
            raise ValueError("Frozen reference source changed")
    result, attempt_ids = retry_call(output / "evaluation_attempts", phase="assessment", code=code,
                                     context=assessment_context, call=lambda: problem.assess(output, manifest, code),
                                     max_attempts=manifest.get("infrastructure_attempts", 1))
    save_json(output / "outer_assessment.json", {**result, "kind": selection["kind"], "evaluation_attempt": attempt_ids[-1],
              "evaluation_attempts": attempt_ids,
              **assessment_context, "not_search_feedback": True})
    print(f"Final assessment saved separately to {output / 'outer_assessment.json'}")


def llm_profile(value):
    """A profile YAML path, or the bare name of a bundled profile such as "sol"."""
    path = Path(value)
    return PROFILES / f"{value}.yaml" if not path.suffix and len(path.parts) == 1 else path


def build_parser(problem=None):
    """Harness options plus the problem's own options, whose values become frozen settings."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problem", required=True, help="Problem instance as package.module:ATTRIBUTE")
    parser.add_argument("--league-mode", choices=("frozen", "rating"), default="frozen",
                        help="Compatibility preset: frozen= frozen/points/native; rating= island/rating/round-robin")
    parser.add_argument("--league-schedule", choices=("frozen", "island"),
                        help="Opponent scheduling; overrides the preset without changing scorer or selector")
    parser.add_argument("--league-score", choices=("points", "rating"),
                        help="Problem-native aggregate points or source-level Bradley-Terry ratings")
    parser.add_argument("--final-selection", choices=("native", "round-robin"),
                        help="Independent final selector: problem-native frozen pool, or fresh pairwise rating tournament")
    parser.add_argument("--rating-top-k", type=int, default=2, help="Representatives per island with the island schedule (default 2)")
    parser.add_argument("--rating-prior-sigma", type=float, default=2.0,
                        help="Symmetric Bradley-Terry Gaussian prior standard deviation (default 2)")
    parser.add_argument("--rating-history", action=argparse.BooleanOptionalAction, default=True,
                        help="Include historical champions in island stages; population draws remain (default enabled)")
    parser.add_argument("--iterations", type=int, help="Total proposal slots; use explicit independent scheduling controls")
    parser.add_argument("--validation-seed-interval", type=int,
                        help="Proposals sharing validation seeds (with --iterations; default 1)")
    parser.add_argument("--rescore-on", choices=("none", "validation", "league", "both"),
                        help="Retained-program evaluation trigger (default none); rating fits always consume new games")
    parser.add_argument("--league-refresh-interval", type=int,
                        help="Proposals per frozen snapshot or rating tournament; required for explicit league schedules")
    parser.add_argument("--archive-ties", choices=("incumbent", "source"),
                        help="Archive tie rule, independent of schedule (explicit default incumbent; legacy defaults preserved)")
    parser.add_argument("--epochs", type=int, default=2,
                        help="Legacy budget/schedule grouping; use --iterations for independent controls")
    parser.add_argument("--iterations-per-epoch", type=int, default=3,
                        help="Proposals per common-seed round; in IID mode only multiplies --epochs to set the total budget")
    parser.add_argument("--validation-mode", choices=("round", "iid"), default="round",
                        help="round: rotate seeds and re-score retained programs; iid: fresh seed per proposal, no re-scoring, independent draws within parallel batches")
    parser.add_argument("--final-repetitions", type=int, default=3,
                        help="Validation seeds in the final common-schedule selection (default 3)")
    parser.add_argument("--num-islands", type=int, default=2,
                        help="Round-robin proposal islands (default 2)")
    parser.add_argument("--parallel-proposals", type=int, default=1,
                        help="Proposals evaluated at once, on distinct islands (default 1: strictly sequential); "
                             "also bounds concurrent refresh and final-selection evaluations")
    parser.add_argument("--population-size", type=int, default=24,
                        help="Total live population capacity, not a per-island quota (default 24)")
    parser.add_argument("--max-elites-per-island", type=int,
                        help="Per-island distinct-code elite/archive and final-candidate cap; island schedule defaults to ceil(12/islands)")
    parser.add_argument("--refresh-elites-per-island", type=int,
                        help="Refresh top last-known elites per island; others retain eligible, marked stale fitness")
    parser.add_argument("--retain", type=int, default=4,
                        help="Uncapped-archive shortlist leaders at finish (and each legacy round); does not truncate the live population")
    parser.add_argument("--initialization-attempts", type=int, default=3,
                        help="Maximum LM-generated initialization/repair attempts before aborting")
    parser.add_argument("--infrastructure-attempts", type=int, default=DEFAULT_INFRASTRUCTURE_ATTEMPTS,
                        help="Total evaluator attempts on infrastructure failure, including the initial attempt "
                             "(default 3); candidate faults are not retried")
    parser.add_argument("--feedback-max-bytes", type=int,
                        help="UTF-8 evaluation-feedback allowance; defaults to the problem's limit (otherwise 4000), frozen on resume")
    parser.add_argument("--rationale-inclusion-probability", type=inclusion_probability,
                        default=DEFAULT_RATIONALE_INCLUSION_PROBABILITY,
                        help="One all-or-none draw for inherited design notes per proposal (default 0.5); every response still requests its own note")
    parser.add_argument("--initial-from", type=Path,
                        help="Share a start: re-score a prior run's initialization directory (policy and note); no initialization inference")
    parser.add_argument("--llm-config", type=llm_profile, default=DEFAULT_CONFIG,
                        help="OpenRouter/direct OpenAI/Pi subscription profile YAML or bundled profile name (luna, sol, deepseek, codex, ...); "
                             "applies to initialization and every proposal")
    parser.add_argument("--resume-from", type=Path,
                        help="Continue a stopped search in a new output directory; inherit its frozen settings")
    parser.add_argument("--resume-in-place", action="store_true", help="Keep the run directory; publish a new immutable manifest revision")
    parser.add_argument("--resume-checkpoint", type=Path, help="Explicit checkpoint directory for an audited rollback")
    parser.add_argument("--accept-protocol-change", action="store_true", help="Explicitly record changed elite/refresh/final-selection/execution policy")
    parser.add_argument("--accept-code-change", action="append", default=[], metavar="PROVENANCE_PATH",
                        help="Deprecated compatibility option; source changes are recorded without acknowledgement")
    parser.add_argument("--output", type=Path, required=True, help="Run directory (created by --run)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="Explicitly start billable LM evolution")
    action.add_argument("--assess", action="store_true", help="Assess the frozen winner once on the problem's final test")
    action.add_argument("--pause", action="store_true", help="Request cooperative pause before the next proposal; no new inference")
    options = {}
    if problem is not None and problem.league is not None:
        league = parser.add_argument_group("league options (frozen per campaign)")
        for name, text in LEAGUE_OPTIONS.items():
            default = getattr(problem.league, name)
            league.add_argument(f"--league-{name.replace('_', '-')}", type=int, default=default,
                                help=f"{text} (default {default})")
    if problem is not None:
        group = parser.add_argument_group(f"{problem.name} problem options")
        problem.add_arguments(group)
        for item in group._group_actions:
            if not item.option_strings:
                raise ValueError("Problem arguments must be --options, not positionals")
            options[item.dest] = item.option_strings[0]
    return parser, options


def _json_value(value):
    return str(value) if isinstance(value, Path) else list(value) if isinstance(value, tuple) else value


def _problem_spec(argv):
    """Pre-parse --problem so its options join the full parser and --help."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--problem")
    return pre.parse_known_args(argv)[0].problem


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    spec = _problem_spec(argv)
    parser, options = build_parser(load_problem(spec) if spec else None)
    args = parser.parse_args(argv)
    args.explicit_options = {value.split("=", 1)[0] for value in argv if value.startswith("--")}
    args.problem_options = options
    args.problem_settings = {key: _json_value(getattr(args, key)) for key in options}
    if args.resume_in_place:
        if not args.resume_from:
            parser.error("--resume-in-place requires --resume-from")
        if args.output.resolve() != args.resume_from.resolve():
            parser.error("In-place output must equal the source run")
    if (args.resume_checkpoint or args.accept_protocol_change) and not args.resume_from:
        parser.error("Checkpoint/protocol migration requires --resume-from")
    try:
        if not args.resume_from:
            elites.validate(args.max_elites_per_island, args.refresh_elites_per_island)
    except ValueError as error:
        parser.error(str(error))
    if args.initial_from and (args.resume_from or args.assess):
        parser.error("--initial-from applies only to a fresh --run")
    if args.resume_from and args.assess:
        parser.error("--resume-from cannot be combined with final assessment")
    if args.accept_code_change and not args.resume_from:
        parser.error("--accept-code-change requires --resume-from")
    if min(args.epochs, args.iterations_per_epoch, args.retain, args.initialization_attempts,
           args.infrastructure_attempts, args.final_repetitions) < 1:
        parser.error("Counts must be positive")
    if not 1 <= args.num_islands <= args.population_size:
        parser.error("Island count must be positive and no greater than population capacity")
    if args.pause:
        json.loads(resume.manifest_path(args.output).read_text())  # require an existing valid run
        save_json(args.output / "pause_requested.json", {"reason": "Explicit user cooperative pause"})
        print("Pause requested; the running campaign will stop at its next safe boundary")
    elif args.assess:
        assess(args.output)
    else:
        asyncio.run(search(args))
