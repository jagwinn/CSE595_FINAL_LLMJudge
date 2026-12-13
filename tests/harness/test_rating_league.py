"""Pair identity/state contracts and one real-worker offline rating campaign."""
from functools import partial
import json

import pytest

pytest.importorskip("scipy")

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase
from evolve_harness import elites, league_components, rating_league, rating_scoring, resume, search
from evolve_harness.league import LeagueSettings
from evolve_harness.pairwise import game_jobs, play_games, source
from evolve_harness.records import digest, save_json
from harness_offline import LEAGUE_SPEC, OfflineLeagueLLM, offline_config


def test_pair_cache_and_source_ratings_are_single_observations():
    a = source("def move(h): return 0\n")
    b = source("def move(h): return 1\n")
    jobs = game_jobs([(a, b), (b, a), (a, a)], [{"seed": 42, "policy_seed": "independent"}], "protocol")
    assert len(jobs) == 2 and {tuple(job["players"]) for job in jobs} == {
        (a["source_sha256"], b["source_sha256"]), (b["source_sha256"], a["source_sha256"])}

    class Evaluator:
        calls = 0
        def play_pairs(self, jobs, context):
            self.calls += 1
            return [{"game_id": job["game_id"], "score": float(job["players"][0] == b["source_sha256"]),
                     "termination": "completed", "player_metrics": [{}, {}]} for job in jobs]

    evaluator = Evaluator()
    records = play_games(evaluator, jobs, {})
    cached = play_games(evaluator, jobs, {}, {row["game_id"]: row for row in records})
    assert cached == records and evaluator.calls == 1
    league = rating_scoring.RatingScorer(2.0, "protocol")
    bundle = {"sources": {item["source_sha256"]: item["code"] for item in (a, b)}, "games": records}
    context = {"seeds": [42], "sample_index": 0, "proposal_index": 0}
    league.ingest(bundle, context)
    before = json.loads(json.dumps(league.state()))
    assert league.ingest(bundle, context) == []
    assert league.state() == before
    original, migrant = [Program(id=str(index), code=b["code"]) for index in range(2)]
    for program in (original, migrant):
        league.update_program(program)
    assert original.metrics == migrant.metrics
    assert original.metrics["combined_score"] > league.program_metrics(a["code"])["combined_score"]
    assert original.metrics["rating_games"] == 2
    conflicting = json.loads(json.dumps(bundle))
    conflicting["games"][0]["score"] = 1 - conflicting["games"][0]["score"]
    with pytest.raises(RuntimeError, match="conflicting outcomes"):
        league.ingest(conflicting, context)
    assert league.state() == before
    bad = json.loads(json.dumps(records))
    bad[0]["player_metrics"][0]["combined_score"] = .9
    with pytest.raises(RuntimeError, match="reserved"):
        play_games(evaluator, jobs, {}, {row["game_id"]: row for row in bad})
    league.set_pool([a["source_sha256"]])
    assert league.games == before["games"] and league.revision == before["revision"] + 1
    assert league.program_metrics(a["code"])["combined_score"] == 0.5
    # Reprojection of the uncapped/global archive must keep tied incumbents,
    # regardless of program ID order, but still admit a genuinely higher rank.
    tied = json.loads(json.dumps(bundle))
    for row in tied["games"]:
        row["score"] = 0.5
    tied_scorer = rating_scoring.RatingScorer(2.0, "protocol")
    tied_scorer.ingest(tied, context)
    database = ProgramDatabase(DatabaseConfig(num_islands=2, population_size=4, archive_size=1, embedding_model=None,
                                              feature_dimensions=["complexity"], feature_bins={"complexity": 2}))
    for index, (key, code) in enumerate((("z-incumbent", a["code"]), ("a-challenger", b["code"]))):
        program = Program(id=key, code=code)
        tied_scorer.update_program(program)
        database.add(program, target_island=index)
    assert database.archive == {"z-incumbent"}
    tied_scorer.update_population(database, search.rebuild_population_indexes, None, True)
    assert database.archive == {"z-incumbent"}
    league.update_population(database, search.rebuild_population_indexes, None, True)
    assert database.archive == {"a-challenger"}


def test_island_entry_and_tournament_use_the_incumbent_elite_slate(tmp_path):
    old_code, new_code = sorted(["def move(h): return 0\n", "def move(h): return 1\n"], key=digest, reverse=True)
    old, new = source(old_code), source(new_code)
    class Draws:
        def play_pairs(self, jobs, context):
            return [{"game_id": job["game_id"], "score": .5, "termination": "completed", "player_metrics": [{}, {}]}
                    for job in jobs]
    evaluator = Draws()
    scorer = rating_scoring.RatingScorer(2.0, "protocol")
    scorer.ingest({"sources": {digest(code): code for code in (old_code, new_code)},
                   "games": play_games(evaluator, game_jobs([(old, new)], [{"seed": 42}], "protocol"), {})},
                  {"seeds": [42], "sample_index": 0, "proposal_index": 0})
    database = ProgramDatabase(DatabaseConfig(num_islands=1, population_size=4, archive_size=1, embedding_model=None,
                                feature_dimensions=["complexity"], feature_bins={"complexity": 2}),
                                population_strategy=elites.strategy(search.admit_evaluated, 1, strict_improvement=True))
    for key, code in (("incumbent", old_code), ("challenger", new_code)):
        candidate = Program(id=key, code=code)
        scorer.update_program(candidate)
        database.add(candidate, target_island=0)
    assert database.archive == {"incumbent"}
    assert [p.id for p in elites.slate(database, 1, preserve_ties=True)] == ["incumbent"]
    island = rating_league.RatingLeague(rating_league.IslandSettings(),
                LeagueSettings(recent_champions=1, older_champions=0, population_draws=0, champions_per_round=1), [new_code])
    assert island.opponents(scorer, database, 0, 1, preserve_ties=True) == [old]
    problem = search.load_problem(LEAGUE_SPEC)
    context = {"league_key": "1", "seeds": [43], "sample_index": 1, "proposal_index": 2, "infrastructure_attempts": 1}
    island.refresh(scorer, database, evaluator, problem, {}, context, tmp_path / "attempts", maximum=1,
                   workers=1, ordered_map=search.ordered_map, rebuild=search.rebuild_population_indexes, preserve_ties=True)
    assert island.stages["1"]["representatives"] == [[digest(old_code)]]
    assert database.archive == {"incumbent"}


def test_rating_campaign_orders_results_resumes_and_uses_fresh_final_games(tmp_path, monkeypatch, capsys):
    parent, child = tmp_path / "parent", tmp_path / "child"
    monkeypatch.setattr(search, "load_llm_config", partial(offline_config, client=OfflineLeagueLLM))
    config = search.make_config
    def frequent_migration(*args, **kwargs):
        value = config(*args, **kwargs)
        value.database.migration_interval = 1  # exercise copies without a long campaign
        return value
    monkeypatch.setattr(search, "make_config", frequent_migration)
    applied, stages = [], []
    finalize, refresh = rating_scoring.RatingScorer.prepare_child, rating_league.RatingLeague.refresh
    def observed(self, iteration, *args, **kwargs):
        result = finalize(self, iteration, *args, **kwargs)
        applied.append(iteration)
        return result
    def pause_after_refresh(self, *args, **kwargs):
        result = refresh(self, *args, **kwargs)
        stages.append(list(self.stages))
        save_json(parent / "pause_requested.json", {"reason": "prepared rating refresh"})
        return result
    monkeypatch.setattr(rating_scoring.RatingScorer, "prepare_child", observed)
    monkeypatch.setattr(rating_league.RatingLeague, "refresh", pause_after_refresh)
    argv = ["--problem", LEAGUE_SPEC, "--league-mode", "rating", "--iterations", "6",
            "--league-refresh-interval", "2", "--parallel-proposals", "2", "--num-islands", "2",
            "--population-size", "8", "--max-elites-per-island", "2"]
    search.main([*argv, "--output", str(parent)])
    preview = json.loads(capsys.readouterr().out)
    assert preview["rating"]["game_budget"]["entry_games_per_proposal_max"] == 4
    assert preview["evaluation_schedule"]["rescore_on"] == "none"
    assert not parent.exists()
    search.main([*argv, "--output", str(parent), "--run"])
    assert json.loads((parent / "status.json").read_text())["stage"] == "paused"
    assert applied == [1, 2] and stages == [["1"]]
    manifest = json.loads((parent / "manifest.json").read_text())
    saved = resume.prepare(parent, manifest)
    initial_state = saved["league"]
    assert initial_state["stages"]["1"]["evaluation_attempts"]
    initial_rating = saved["rating"]
    assert initial_rating["ratings"] and initial_rating["pool"]
    assert json.loads((saved["database"] / "metadata.json").read_text())["last_migration_generation"] > 0
    with pytest.raises(ValueError, match="retain --league-mode"):
        search.main(["--problem", LEAGUE_SPEC, "--output", str(child), "--resume-from", str(parent), "--league-mode", "frozen"])
    with pytest.raises(ValueError, match="retain --rating-history"):
        search.main(["--problem", LEAGUE_SPEC, "--output", str(child), "--resume-from", str(parent), "--no-rating-history"])
    monkeypatch.setattr(rating_league.RatingLeague, "refresh", refresh)
    search.main(["--problem", LEAGUE_SPEC, "--output", str(child), "--resume-from", str(parent), "--run"])
    assert applied == [1, 2, 3, 4, 5, 6]
    selection = json.loads((child / "selection.json").read_text())
    assert selection["kind"] == "candidate" and not selection["outer_evaluated"]
    pointer = json.loads((child / "checkpoint.json").read_text())
    checkpoint = child / pointer["directory"]
    scheduler = json.loads((checkpoint / "league.json").read_text())
    state = json.loads((checkpoint / "rating.json").read_text())
    assert scheduler["stages"]["1"] == initial_state["stages"]["1"]  # prepared stage is not played again
    assert all(state["games"][key] == row for key, row in initial_rating["games"].items())
    population = [json.loads(path.read_text()) for path in (checkpoint / "database/programs").glob("*.json")]
    by_source = {}
    for program in population:
        metrics = program["metrics"]
        assert metrics["rating_revision"] == state["revision"]
        assert "rating_pending" not in metrics
        key = digest(program["code"])
        assert key in state["ratings"]
        if key in by_source:
            assert metrics == by_source[key]
        by_source[key] = metrics
    final = json.loads((child / selection["rating"]["file"]).read_text())
    assert not state["games"].keys() & final["games"].keys()
    assert all(row["case"]["seed"] >= 100042 for row in final["games"].values())
    assert len(final["games"]) == selection["rating"]["fresh_final_games"]
    requests = [json.loads(path.read_text()) for path in child.glob("evaluation_attempts/*/request.json")]
    assert sum(row["phase"] == "initialization" for row in requests) == 1
    resume.verify_lineage(json.loads((child / "manifest.json").read_text()))
    search.main(["--problem", LEAGUE_SPEC, "--output", str(child), "--assess"])
    assert json.loads((child / "outer_assessment.json").read_text())["valid"]


def test_league_components_resolve_presets_and_independent_overrides():
    from types import SimpleNamespace
    C = league_components.LeagueComponents
    assert league_components.resolve(SimpleNamespace()) == C("frozen", "points", "native")
    assert league_components.resolve(SimpleNamespace(league_mode="rating")) == C("island", "rating", "round-robin")
    assert league_components.resolve(SimpleNamespace(league_score="rating")) == C("frozen", "rating", "native")
    assert league_components.resolve(SimpleNamespace(final_selection="round-robin")) == C("frozen", "points", "round-robin")
    assert league_components.from_manifest({"league_mode": "rating"}) == C("island", "rating", "round-robin")
    with pytest.raises(ValueError, match="island\\+points"):
        league_components.resolve(SimpleNamespace(league_schedule="island"))


def test_frozen_ratings_preserve_pool_schedule_refresh_and_resume(tmp_path, monkeypatch):
    parent, child = tmp_path / "parent", tmp_path / "child"
    monkeypatch.setattr(search, "load_llm_config", partial(offline_config, client=OfflineLeagueLLM))
    refresh = search.refresh_rated_population
    refreshed = []
    def pause_after_refresh(*args, **kwargs):
        result = refresh(*args, **kwargs)
        refreshed.append(args[6]["league_key"])
        save_json(parent / "pause_requested.json", {"reason": "prepared frozen rating refresh"})
        return result
    monkeypatch.setattr(search, "refresh_rated_population", pause_after_refresh)
    search.main(["--problem", LEAGUE_SPEC, "--output", str(parent), "--run", "--league-score", "rating",
                 "--iterations", "6", "--league-refresh-interval", "2", "--rescore-on", "league",
                 "--num-islands", "2", "--parallel-proposals", "2", "--population-size", "8"])
    manifest = json.loads((parent / "manifest.json").read_text())
    assert manifest["league_components"] == {"schedule": "frozen", "score": "rating", "final_selection": "native"}
    assert manifest.get("max_elites_per_island") is None  # scoring alone does not change elite allocation
    assert refreshed == ["1"]
    saved = resume.prepare(parent, manifest)
    assert saved["league"]["snapshots"]["1"]
    assert "history" not in saved["rating"] and "games" not in saved["league"]
    revision = saved["rating"]["revision"]
    with pytest.raises(ValueError, match="retain --league-schedule"):
        search.main(["--problem", LEAGUE_SPEC, "--output", str(child), "--resume-from", str(parent),
                     "--league-schedule", "island"])
    with pytest.raises(ValueError, match="retain --final-selection"):
        search.main(["--problem", LEAGUE_SPEC, "--output", str(child), "--resume-from", str(parent),
                     "--final-selection", "round-robin"])
    monkeypatch.setattr(search, "refresh_rated_population", refresh)
    # Equivalent preset + overrides must not be mistaken for a method change.
    search.main(["--problem", LEAGUE_SPEC, "--output", str(child), "--resume-from", str(parent), "--run",
                 "--league-mode", "rating", "--league-schedule", "frozen", "--final-selection", "native"])
    pointer = json.loads((child / "checkpoint.json").read_text())
    checkpoint = child / pointer["directory"]
    state = json.loads((checkpoint / "rating.json").read_text())
    assert state["revision"] > revision
    frozen = json.loads((checkpoint / "league.json").read_text())
    assert frozen["snapshots"]["1"] == saved["league"]["snapshots"]["1"]
    assert set(state["pool"]) == {entry["source_sha256"] for entry in frozen["snapshots"]["2"]["entries"]}
    contexts = [json.loads(path.read_text()) for root in (parent, child)
                for path in root.glob("epoch_*/proposal_*/context.json")
                if list(path.parent.glob("generations/*/request.json"))]
    for context in contexts:
        key = context["evaluation_context"]["league_key"]
        expected = [entry["source_sha256"] for entry in frozen["snapshots"][key]["entries"]]
        assert context["rating"]["opponents"] == expected
    attempts = [json.loads(path.read_text()) for path in child.glob("evaluation_attempts/*/request.json")]
    assert not any(row["phase"] in ("rating_local", "rating_cross") for row in attempts)
    assert sum(row["phase"] == "rating_frozen_refresh" and row["context"]["league_key"] == "1" for row in attempts) == sum(
        json.loads(path.read_text())["phase"] == "rating_frozen_refresh"
        for path in parent.glob("evaluation_attempts/*/request.json"))
    selection = json.loads((child / "selection.json").read_text())
    assert selection["final_selection"] == "native" and "rating" not in selection
    assert selection["league"]["file"] == "league/final.json"
    assert json.loads((checkpoint / "database/metadata.json").read_text())["archive"]
    resume.verify_lineage(json.loads((child / "manifest.json").read_text()))


def test_points_search_can_use_the_shared_round_robin_selector(tmp_path, monkeypatch):
    output = tmp_path / "points-round-robin"
    monkeypatch.setattr(search, "load_llm_config", partial(offline_config, client=OfflineLeagueLLM))
    search.main(["--problem", LEAGUE_SPEC, "--output", str(output), "--run",
                 "--iterations", "2", "--league-refresh-interval", "2", "--parallel-proposals", "2",
                 "--max-elites-per-island", "2", "--final-selection", "round-robin"])
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["league_components"] == {"schedule": "frozen", "score": "points", "final_selection": "round-robin"}
    assert not list(output.glob("checkpoints/*/rating.json"))
    for path in output.glob("epoch_*/proposal_*/context.json"):
        assert "rating" not in json.loads(path.read_text())
    selection = json.loads((output / "selection.json").read_text())
    assert selection["kind"] == "candidate" and selection["final_selection"] == "round-robin"
    final = json.loads((output / selection["rating"]["file"]).read_text())
    assert all(row["case"]["seed"] >= 100042 for row in final["games"].values())
    search.main(["--problem", LEAGUE_SPEC, "--output", str(output), "--assess"])
    assert json.loads((output / "outer_assessment.json").read_text())["valid"]
