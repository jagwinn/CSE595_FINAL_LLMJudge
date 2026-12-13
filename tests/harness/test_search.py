"""End-to-end toy campaigns: real OpenEvolve workers and sandbox, offline LLM, no API calls."""
import asyncio
import json
import multiprocessing
import os
import signal

import pytest
from openevolve.database import Program
from openevolve.population import PopulationStrategy

from evolve_harness import resume, search
from evolve_harness.journal import controller_logs, record_generations
from evolve_harness.llm.openrouter import DEFAULT_CONFIG
from evolve_harness.problem import load_problem
from evolve_harness.records import save_json, sha256
from harness_offline import INITIAL, SPEC, OfflineLLM, offline_config

TOY = ["--toy-points", "120", "--toy-workers", "2"]


def run(monkeypatch, *argv):
    monkeypatch.setattr(search, "load_llm_config", offline_config)
    search.main(["--problem", SPEC, *TOY, *argv])


def test_dry_run_previews_problem_settings_without_credentials(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OR_KEY", raising=False)
    search.main(["--problem", SPEC, "--output", str(tmp_path / "run"), "--toy-points", "90"])
    preview = json.loads(capsys.readouterr().out)
    assert preview["mode"].startswith("dry-run") and preview["feedback_max_bytes"] == 4000
    assert preview["problem_settings"] == {"toy_points": 90, "toy_workers": 2}
    assert preview["problem_description"]["development_points"] == 72
    assert preview["llm_models"] == ["openai/gpt-6-luna"] and preview["llm_provider"]["zdr"] is True
    assert preview["rotation_seeds"] == [42, 43] and preview["final_selection_seeds"] == [100042, 100043, 100044]
    assert not (tmp_path / "run").exists()
    parser, options = search.build_parser(load_problem(SPEC))
    assert options == {"toy_points": "--toy-points", "toy_workers": "--toy-workers"}
    assert "--toy-points" in parser.format_help()
    assert search.llm_profile("sol") == DEFAULT_CONFIG.with_name("sol.yaml")
    assert search.llm_profile("custom/sol.yaml") == search.Path("custom/sol.yaml")
    search.main(["--problem", SPEC, "--output", str(tmp_path / "run"), "--llm-config", "deepseek"])
    assert json.loads(capsys.readouterr().out)["llm_models"] == ["deepseek/deepseek-v4.1-flash-1017"]


def test_toy_campaign_selects_assesses_once_and_records_prompts(tmp_path, monkeypatch):
    output = tmp_path / "runs" / "toy"
    run(monkeypatch, "--output", str(output), "--run", "--epochs", "2", "--iterations-per-epoch", "2",
        "--num-islands", "2", "--population-size", "8", "--max-elites-per-island", "2",
        "--rationale-inclusion-probability", "1")
    status = json.loads((output / "status.json").read_text())
    assert status["stage"] == "complete" and status["completed_proposals"] == 4
    selection = json.loads((output / "selection.json").read_text())
    assert selection["kind"] == "candidate" and selection["combined_score"] > .5
    assert not selection["outer_evaluated"] and selection["reference_label"] == "x_only"
    assert "x * x" in (output / "selected_policy.py").read_text()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["problem"] == SPEC and manifest["problem_settings"] == {"toy_points": 120, "toy_workers": 2}
    assert manifest["archive_dimensions"] == {"feature_count": 8} and manifest["max_source_bytes"] == 16000
    assert manifest["session_id"].startswith("toy-")
    assert {"toy_problem/problem.py", "evolve_harness/search.py", "openevolve/prompt/sampler.py"} <= set(manifest["code_provenance"])
    assert json.loads((output / "initialization/result_1.json").read_text())["valid"]
    assert (output / "initialization/initial_policy.py").read_text() == INITIAL
    requests = sorted(output.glob("epoch_*/proposal_*/generations/*/request.json"))
    assert len(requests) == 4
    first = json.loads(requests[0].read_text())["messages"][0]["content"]
    assert first.count(INITIAL.strip()) == 1 and "<design_rationale>" in first
    assert "Archive coordinates (diversity cells, not penalties): feature_count=1" in first
    assert "Start from the raw input only." in first  # p=1 shows the parent's note
    assert json.loads(requests[0].read_text())["system"].startswith("Evolve a deterministic feature program")
    assert all(json.loads(p.read_text())["problem"] == SPEC for p in output.glob("epoch_*/proposal_*/context.json"))
    assert json.loads((output / "api_cost_summary.json").read_text())["cost_status"] == "not_started"
    search.main(["--problem", SPEC, "--output", str(output), "--assess"])
    assessment = json.loads((output / "outer_assessment.json").read_text())
    assert assessment["not_search_feedback"] and assessment["kind"] == "candidate"
    assert assessment["test_rmse"] < assessment["reference_test_rmse"]
    with pytest.raises(FileExistsError):
        search.main(["--problem", SPEC, "--output", str(output), "--assess"])
    with pytest.raises(FileExistsError):  # never overwrite or duplicate a run directory
        run(monkeypatch, "--output", str(output), "--run")


def test_final_candidate_faults_are_private_rejections_not_infrastructure_scores(tmp_path, monkeypatch):
    from evolve_harness.problem import InvalidCandidate
    from evolve_harness.records import digest

    secret = "offline-secret-token"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)

    class Evaluator:
        def evaluate(self, code, seeds):
            if code == "invalid":
                raise InvalidCandidate("resource limit", stage="isolated_execution",
                                       details={"returncode": -9, "nested": {"token": secret}}, worker_output=secret)
            if code == "infrastructure":
                raise RuntimeError("server unavailable")
            return {"combined_score": .6}, {"evaluation": "valid-evidence"}

    def score(code):
        return search.score_final_candidate(Evaluator(), digest(code), code, [100042], tmp_path)

    results = search.ordered_map(score, ["invalid", "valid"], 2)
    assert [row["valid"] for row in results] == [False, True]
    assert results[0]["combined_score"] == 0 and secret not in json.dumps(results)
    directory = tmp_path / results[0]["failure_record"]
    assert json.loads((directory / "failure.json").read_text())["details"] == {
        "returncode": -9, "nested": {"token": "[REDACTED]"}}
    assert (directory / "worker.log").read_text() == "[REDACTED]"
    with pytest.raises(RuntimeError, match="server unavailable"):
        score("infrastructure")
    assert (tmp_path / "final_selection" / digest("infrastructure") / "failure/failure.json").exists()


def test_all_invalid_finalists_produce_no_winner_or_assessment(tmp_path, monkeypatch):
    from evolve_harness.problem import InvalidCandidate

    problem = load_problem(SPEC)
    class InvalidFinal:
        def evaluate(self, code, seeds):
            raise InvalidCandidate("final candidate exceeded its limit", stage="isolated_execution")
    monkeypatch.setattr(problem, "reference_score", None)
    monkeypatch.setattr(problem, "make_final_evaluator", lambda *args: InvalidFinal())
    output = tmp_path / "all-invalid"
    run(monkeypatch, "--output", str(output), "--run", "--epochs", "1", "--iterations-per-epoch", "2",
        "--num-islands", "2", "--population-size", "8", "--max-elites-per-island", "2")
    assert json.loads((output / "status.json").read_text())["stage"] == "complete"
    selection = json.loads((output / "selection.json").read_text())
    assert selection["kind"] == "none" and selection["combined_score"] is None
    assert selection["candidates"] and not any(row["valid"] for row in selection["candidates"])
    assert not (output / "selected_policy.py").exists()
    with pytest.raises(ValueError, match="No valid candidate"):
        search.assess(output)
    assert not (output / "outer_assessment_started.json").exists()


def test_pause_then_resume_continues_one_campaign(tmp_path, monkeypatch):
    parent, child = tmp_path / "runs" / "parent", tmp_path / "runs" / "child"
    original = search.run_batch

    async def pause_after_first(launches, *, timeout):
        await original(launches, timeout=timeout)
        if not (parent / "pause_requested.json").exists() and not list(parent.glob("source/pause_requested.json")):
            save_json(parent / "pause_requested.json", {"reason": "offline cooperative pause"})
    monkeypatch.setattr(search, "run_batch", pause_after_first)
    run(monkeypatch, "--output", str(parent), "--run", "--epochs", "2", "--iterations-per-epoch", "2",
        "--feedback-max-bytes", "12000")
    status = json.loads((parent / "status.json").read_text())
    assert status["stage"] == "paused" and status["completed_proposals"] == 1
    assert not (parent / "selection.json").exists()
    monkeypatch.setattr(search, "run_batch", original)
    with pytest.raises(ValueError, match="retain --toy-points"):
        search.main(["--problem", SPEC, "--toy-points", "180", "--output", str(child), "--resume-from", str(parent)])
    with pytest.raises(ValueError, match="retain --epochs"):
        run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--epochs", "3")
    with pytest.raises(ValueError, match="retain --feedback-max-bytes"):
        run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--feedback-max-bytes", "4000")
    frozen = {str(p.relative_to(parent)): p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    changed_protocol = {**json.loads((parent / "manifest.json").read_text()),
                        "execution_protocol": {"cumulative_wall_seconds": 30}}
    with pytest.raises(ValueError, match="accept-protocol-change"):
        resume.prepare(parent, changed_protocol)
    accepted = resume.prepare(parent, changed_protocol, accept_protocol_change=True)
    assert accepted["lineage"]["protocol_changes"]["execution_protocol"] == {
        "previous": None, "current": {"cumulative_wall_seconds": 30}}
    assert frozen == {str(p.relative_to(parent)): p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    provenance = search.provenance
    monkeypatch.setattr(search, "provenance", lambda problem: {**provenance(problem), "source-drift-test.py": "changed"})
    refresh = search.refresh_population

    def scheduled_refresh(*args, **kwargs):
        assert not kwargs.get("verify_only"), "Source drift must not trigger strict stored-fitness verification"
        return refresh(*args, **kwargs)

    monkeypatch.setattr(search, "refresh_population", scheduled_refresh)
    run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--run")
    manifest = json.loads((child / "manifest.json").read_text())
    assert manifest["continuation"]["completed_proposals"] == 1
    assert manifest["continuation"]["changed_implementation"]["source-drift-test.py"] == {
        "previous": None, "current": "changed"}
    assert manifest["session_id"] == json.loads((parent / "manifest.json").read_text())["session_id"]
    assert manifest["feedback_max_bytes"] == 12_000
    for directory in (parent, child):
        assert all(json.loads(path.read_text())["feedback_max_bytes"] == 12_000
                   for path in directory.glob("epoch_*/proposal_*/context.json"))
    assert json.loads((child / "status.json").read_text())["stage"] == "complete"
    assert (child / "selection.json").exists() and not list((child / "initialization").glob("attempt_*"))
    assert frozen == {str(p.relative_to(parent)): p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    resume.verify_lineage(manifest)


def test_batched_campaign_keeps_per_proposal_records(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Parallel proposals"):
        run(monkeypatch, "--output", str(tmp_path / "bad"), "--parallel-proposals", "3", "--num-islands", "2")
    output = tmp_path / "runs" / "toy"
    run(monkeypatch, "--output", str(output), "--run", "--epochs", "2", "--iterations-per-epoch", "3",
        "--num-islands", "2", "--parallel-proposals", "2", "--max-elites-per-island", "2")
    assert json.loads((output / "status.json").read_text())["completed_proposals"] == 6
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["parallel_proposals"] == 2 and manifest["scheduling"].startswith("Batches of up to 2")
    assert sorted(p.name for p in output.glob("epoch_*/proposal_*")) == [f"proposal_{i:03d}" for i in range(1, 7)]
    assert json.loads((output / "selection.json").read_text())["kind"] == "candidate"


@pytest.mark.parametrize("explicit", [False, True])
def test_iid_parallel_draws_keep_original_scores_and_resume_without_rescoring(tmp_path, monkeypatch, explicit):
    parent, child = tmp_path / "parent", tmp_path / "child"
    batches = []
    original, initialize = search.run_batch, search.initialize

    async def initial_with_feedback(*args, **kwargs):
        code, metrics, metadata, artifacts = await initialize(*args, **kwargs)
        return code, metrics, metadata, {**artifacts, "feedback": "Initial-draw observation facts."}

    monkeypatch.setattr(search, "initialize", initial_with_feedback)

    def no_refresh(*args, **kwargs):
        pytest.fail("IID mode must not re-score retained programs")

    async def pause_after_batch(launches, *, timeout):
        batches.append(len(launches))
        await original(launches, timeout=timeout)
        save_json(parent / "pause_requested.json", {"reason": "offline batch pause"})

    monkeypatch.setattr(search, "refresh_population", no_refresh)
    monkeypatch.setattr(search, "run_batch", pause_after_batch)
    scheduling = (["--iterations", "6", "--validation-seed-interval", "1", "--rescore-on", "none"] if explicit
                  else ["--validation-mode", "iid", "--epochs", "3", "--iterations-per-epoch", "2"])
    run(monkeypatch, "--output", str(parent), "--run", *scheduling, "--num-islands", "3",
        "--parallel-proposals", "3", "--population-size", "12", "--max-elites-per-island", "2")
    assert batches == [3]  # An IID batch can cross the old two-slot budget boundary.
    assert json.loads((parent / "status.json").read_text())["completed_proposals"] == 3
    manifest = json.loads((parent / "manifest.json").read_text())
    assert manifest["proposal_seeds"] == list(range(43, 49))
    assert manifest["validation_seed_interval"] == 1 and manifest["refresh_elites_per_island"] is None
    assert manifest["evaluation_schedule"]["archive_ties"] == "incumbent"
    saved = resume.prepare(parent, manifest)
    before = {p.stem: json.loads(p.read_text()) for p in (saved["database"] / "programs").glob("*.json")}
    with pytest.raises(ValueError, match="retain --validation-mode|explicit schedule"):
        run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--validation-mode", "round")
    if explicit:
        with pytest.raises(ValueError, match="retain --iterations"):
            run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--iterations", "7")

    async def finish_batch(launches, *, timeout):
        batches.append(len(launches))
        await original(launches, timeout=timeout)

    monkeypatch.setattr(search, "run_batch", finish_batch)
    run(monkeypatch, "--output", str(child), "--resume-from", str(parent), "--run")
    assert batches == [3, 3]
    assert json.loads((child / "status.json").read_text())["stage"] == "complete"
    assert not list((child / "initialization").glob("attempt_*"))
    contexts = sorted([*parent.glob("epoch_*/proposal_*/context.json"), *child.glob("epoch_*/proposal_*/context.json")],
                      key=lambda p: p.parent.name)
    assert [json.loads(p.read_text())["seeds"] for p in contexts] == [[seed] for seed in range(43, 49)]
    for index, path in enumerate(contexts, 1):
        assert json.loads(path.read_text())["fitness_epoch"] == index
    after = {p.stem: json.loads(p.read_text()) for p in (child / "epoch_0/population_end/programs").glob("*.json")}
    retained = before.keys() & after.keys()
    assert any(before[key]["artifacts_json"] for key in retained)
    for key in retained:
        assert before[key]["metrics"] == after[key]["metrics"]
        assert before[key]["artifacts_json"] == after[key]["artifacts_json"]
    for program in after.values():
        draw = program["metrics"]["fitness_epoch"]
        assert program["metadata"]["validation_seeds"] == [42 + draw]
        assert program["metrics"]["fitness_is_stale"] == 0
    evidence = [json.loads(p.read_text()) for root in (parent, child) for p in root.glob("evidence/*/result.json")]
    assert sorted(row["seeds"][0] for row in evidence if len(row["seeds"]) == 1) == list(range(42, 49))
    assert all(row["seeds"] == [100042, 100043, 100044] for row in evidence if len(row["seeds"]) > 1)
    request = next(child.glob("epoch_*/proposal_*/generations/*/request.json"))
    assert "assuming iid" in json.loads(request.read_text())["system"].lower()
    attempts = [json.loads(p.read_text()) for p in child.glob("evaluation_attempts/*/request.json")]
    assert sum(row["phase"] == "initialization" for row in attempts) == 1  # inherited, not rerun
    assert sum(row["phase"] == "proposal" for row in attempts) == 6
    assert not any(row["phase"] == "refresh" for row in attempts)
    assert {row["context"]["seeds"][0] for row in attempts if row["phase"] == "proposal"} == set(range(43, 49))


def test_assessment_checks_artifacts_but_records_source_drift_without_blocking(tmp_path, monkeypatch):
    problem = load_problem(SPEC)
    settings = {"toy_points": 120, "toy_workers": 2}
    save_json(tmp_path / "manifest.json", {
        "problem": SPEC, "problem_settings": settings, "problem_description": problem.describe(settings, []),
        "problem_provenance": problem.provenance(settings), "code_provenance": search.provenance(problem),
        "llm_config": str(DEFAULT_CONFIG), "llm_config_sha256": sha256(DEFAULT_CONFIG)})
    save_json(tmp_path / "selection.json", {"kind": "reference", "manifest_sha256": sha256(tmp_path / "manifest.json")})
    manifest_path = tmp_path / "manifest.json"
    original_manifest = manifest_path.read_text()
    manifest_path.write_text(original_manifest + " ")
    with pytest.raises(ValueError, match="Frozen manifest"):
        search.assess(tmp_path)
    assert not (tmp_path / "outer_assessment_started.json").exists()
    manifest_path.write_text(original_manifest)
    before = json.loads(original_manifest)["code_provenance"]
    after = {**before, "evolve_harness/search.py": "changed"}
    monkeypatch.setattr(search, "provenance", lambda problem: after)
    search.assess(tmp_path)
    result = json.loads((tmp_path / "outer_assessment.json").read_text())
    assert result["kind"] == "reference" and result["not_search_feedback"]
    assert result["code_provenance"] == after
    assert result["changed_implementation"] == {
        "evolve_harness/search.py": {"previous": before["evolve_harness/search.py"], "current": "changed"}}
    started = json.loads((tmp_path / "outer_assessment_started.json").read_text())
    assert started["code_provenance"] == after and started["changed_implementation"] == result["changed_implementation"]
    with pytest.raises(FileExistsError):
        search.assess(tmp_path)


def proposal_controller(tmp_path, evaluator_source, model, *, generations=False):
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(evaluator_source)
    initial = tmp_path / "initial.py"
    initial.write_text(INITIAL)
    config = search.make_config(42, problem=load_problem(SPEC))
    for item in config.llm.models + config.llm.evaluator_models:
        item.init_client = OfflineLLM
        item.name = model
    if generations:
        record_generations(config, tmp_path / "proposal" / "generations")
    controller = search.OpenEvolve(str(initial), str(evaluator), config, output_dir=str(tmp_path / "proposal"),
                                   population_strategy=PopulationStrategy(admit=search.admit_evaluated),
                                   island_selector=search.sequential_island)
    controller.database.add(Program(id="seed", code=INITIAL,
                                    metrics={"valid": 1, "combined_score": .4, "feature_count": 1}))
    controller.database.last_iteration = 1
    return controller


def test_batch_applies_results_in_proposal_order(tmp_path):
    # The first proposal's evaluation is slower; its child still enters the population first.
    slow = 'import time\n\n\ndef evaluate(path):\n    time.sleep(2)\n    return {"valid": 1.0, "combined_score": .6, "feature_count": 1.0}\n'
    fast = 'def evaluate(path):\n    return {"valid": 1.0, "combined_score": .7, "feature_count": 1.0}\n'
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with controller_logs():
        first = proposal_controller(tmp_path / "a", slow, "offline")
        database = first.database
        get = database.get
        # Simulate the parent's post-admission lookup disappearing. Both prompts
        # still use the frozen batch-start parent; tracing must use that snapshot.
        database.get = lambda key: None if key == "seed" and any(p.parent_id == "seed" for p in database.programs.values()) else get(key)

        def second():
            controller = proposal_controller(tmp_path / "b", fast, "offline")
            controller.database = controller.evaluator.database = database
            database.last_iteration = 2
            return controller
        asyncio.run(search.run_batch([(tmp_path / "a/proposal", lambda: first), (tmp_path / "b/proposal", second)],
                                     timeout=120))
    children = [program for program in database.programs.values() if program.id != "seed"]
    assert [program.iteration_found for program in children] == [1, 2]
    assert [program.parent_id for program in children] == ["seed", "seed"]
    traces = [json.loads(path.read_text().splitlines()[0]) for path in tmp_path.glob("*/proposal/evolution_trace.jsonl")]
    assert len(traces) == 2
    assert all(row["parent_id"] == "seed" and row["parent_metrics"]["combined_score"] == .4 for row in traces)


def test_batch_freezes_all_parents_before_an_already_completed_result(tmp_path):
    from concurrent.futures import Future
    from openevolve.config import Config, DatabaseConfig
    from openevolve.database import ProgramDatabase
    from openevolve.process_parallel import ProcessParallelController, SerializableResult

    config = Config()
    config.database = DatabaseConfig(num_islands=2, population_size=8, archive_size=4, embedding_model=None,
                                     feature_dimensions=["complexity"], feature_bins={"complexity": 2})
    database = ProgramDatabase(config.database)
    database.add(Program(id="seed", code="def f(): return 0", metrics={"valid": 1.0, "combined_score": .4}), target_island=0)
    parents, applied = [], []

    class Controller:
        def __init__(self, iteration):
            self.iteration = iteration
            self.island_selector = lambda context: (context.iteration - 1) % 2
            self.result_gate = None

        async def run(self, iterations):
            worker = ProcessParallelController(config, "unused-evaluator", database,
                         island_selector=self.island_selector, result_gate=self.result_gate,
                         result_finalizer=lambda iteration, child, artifacts: applied.append(iteration))
            worker.executor = object()  # no process/model: submit supplies a ready result
            def submit(iteration, island):
                parent = database.get_best_program()
                parents.append(parent.id)
                child = Program(id=f"child-{iteration}", code=f"def f(): return {iteration}", parent_id=parent.id,
                                metrics={"valid": 1.0, "combined_score": .4 + .1 * iteration})
                future = Future()
                future.set_result(SerializableResult(child_program_dict=child.to_dict(), parent_id=parent.id,
                                                     iteration=iteration, target_island=island))
                return future
            worker._submit_iteration = submit
            return await worker.run_evolution(self.iteration, iterations)

    asyncio.run(search.run_batch([(tmp_path / "a", lambda: Controller(1)),
                                  (tmp_path / "b", lambda: Controller(2))], timeout=5))
    assert parents == ["seed", "seed"]
    assert applied == [1, 2]
    assert database.programs["child-2"].parent_id == "seed"


def test_worker_deadline_aborts_and_cleans_up(tmp_path):
    before = {p.pid for p in multiprocessing.active_children()}
    with controller_logs():
        controller = proposal_controller(tmp_path, 'def evaluate(path):\n    return {"valid": 1.0, "combined_score": .6, "feature_count": 1.0}\n', "offline-hang")
        with pytest.raises((RuntimeError, TimeoutError)):
            asyncio.run(search.run_proposal(controller, tmp_path / "proposal", timeout=.2))
    assert (tmp_path / "proposal/FATAL.json").exists()
    assert (tmp_path / "proposal/controller_failure/failure.json").exists()
    assert controller.parallel_controller is None
    assert {p.pid for p in multiprocessing.active_children()} <= before


def test_dead_worker_aborts_instead_of_consuming_the_proposal(tmp_path):
    with controller_logs():
        controller = proposal_controller(tmp_path, "import os\n\n\ndef evaluate(path):\n    os._exit(1)\n", "offline")
        with pytest.raises(Exception):
            asyncio.run(search.run_proposal(controller, tmp_path / "proposal", timeout=120))
    failure = json.loads((tmp_path / "proposal/controller_failure/failure.json").read_text())
    assert failure["exception_type"] == "BrokenProcessPool" and (tmp_path / "proposal/FATAL.json").exists()


@pytest.mark.parametrize("model,aborts", [("offline-provider-down", True), ("offline-truncated", False)])
def test_provider_failures_abort_but_unusable_replies_are_invalid_proposals(tmp_path, model, aborts):
    evaluator = 'def evaluate(path):\n    return {"valid": 1.0, "combined_score": .6, "feature_count": 1.0}\n'
    with controller_logs():
        controller = proposal_controller(tmp_path, evaluator, model, generations=True)
        proposal = search.run_proposal(controller, tmp_path / "proposal", timeout=120)
        if aborts:
            with pytest.raises(RuntimeError, match="LLM generation failed after retries"):
                asyncio.run(proposal)
        else:
            asyncio.run(proposal)
    assert (tmp_path / "proposal/FATAL.json").exists() == aborts
    [status] = [json.loads(p.read_text()) for p in (tmp_path / "proposal/generations").glob("*/status.json")]
    assert status["state"] == "error" and status["model_output_fault"] is not aborts


def test_campaign_signal_pause_does_not_return_a_completed_proposal(tmp_path):
    before = {p.pid for p in multiprocessing.active_children()}
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with controller_logs():
        controller = proposal_controller(tmp_path, 'def evaluate(path): return {"valid": 1, "combined_score": .6, "feature_count": 1}\n', "offline-hang")

        async def interrupt():
            asyncio.get_running_loop().call_later(.3, os.kill, os.getpid(), signal.SIGINT)
            await search.run_proposal(controller, tmp_path / "proposal", timeout=10)
        with pytest.raises(search.PauseRequested):
            asyncio.run(interrupt())
    assert (tmp_path / "proposal/PAUSED.json").exists() and not (tmp_path / "proposal/FATAL.json").exists()
    assert controller.parallel_controller is None
    assert {p.pid for p in multiprocessing.active_children()} <= before
    assert {sig: signal.getsignal(sig) for sig in handlers} == handlers
