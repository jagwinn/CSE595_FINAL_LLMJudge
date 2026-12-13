"""LM-created initialization and shared starts; no hosted LM, evaluator infrastructure is faked."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase

from evolve_harness import initialization
from evolve_harness.search import refresh_population
from evolve_harness.problem import InvalidCandidate, load_problem
from evolve_harness.records import digest
from harness_offline import INITIAL, SPEC

PROBLEM = load_problem(SPEC)


@pytest.mark.parametrize("response", ["", "not code", "```python\nx = 1\n```",
    "```python\ndef broken(\n```", "```python\nx=1\n```\n```python\nx=2\n```"])
def test_invalid_module_response(response):
    with pytest.raises(InvalidCandidate):
        initialization.parse_module(response, entrypoint=PROBLEM.entrypoint, max_bytes=PROBLEM.max_source_bytes)


def setup_ensemble(monkeypatch, responses):
    calls, closed = [], []

    class Ensemble:
        last_usage = {"total_tokens": 10}
        models = [SimpleNamespace(client=SimpleNamespace(close=lambda: closed.append(True)))]
        def __init__(self, models):
            self.responses = iter(responses)
        async def generate_with_context(self, system_message, messages):
            calls.append([dict(m) for m in messages])
            return next(self.responses)

    monkeypatch.setattr(initialization, "LLMEnsemble", Ensemble)
    config = SimpleNamespace(llm=SimpleNamespace(models=[]), prompt=SimpleNamespace(system_message="API contract"))
    return config, calls, closed


def test_repairs_failed_first_attempt_and_accepts_below_reference_score(tmp_path, monkeypatch):
    config, calls, closed = setup_ensemble(monkeypatch, [
        f"<design_rationale>Initial design hypothesis.</design_rationale>\n```python\n{INITIAL}# invalid version\n```",
        f"<design_rationale>Revised hypothesis.</design_rationale>\n```python\n{INITIAL}```",
    ])
    evaluated = []
    class Evaluator:
        def evaluate(self, code, seeds):
            evaluated.append(code)
            if "invalid version" in code:
                raise InvalidCandidate("Invalid feature vector")
            return {"combined_score": 0.3, "feature_count": 1}, {"evaluation": "private", "feedback": "facts"}

    code, metrics, metadata, artifacts = asyncio.run(initialization.initialize(
        config, Evaluator(), tmp_path / "init", [42], problem=PROBLEM))
    assert code == INITIAL and metrics["combined_score"] == 0.3 and artifacts == {"feedback": "facts"}
    assert metadata == {"design_rationale": "Revised hypothesis."}
    assert "<design_rationale>" in calls[0][0]["content"] and "def features(x)" in calls[0][0]["content"]
    assert json.loads((tmp_path / "init/result_2.json").read_text())["design_rationale"] == metadata["design_rationale"]
    assert len(evaluated) == 2 and len(calls) == 2 and closed == [True]
    assert "Invalid feature program: Invalid feature vector" in calls[1][-1]["content"]
    assert (tmp_path / "init/initial_policy.py").read_text() == code
    assert json.loads((tmp_path / "init/result_1.json").read_text()) == {
        "valid": False, "reason": "Invalid feature vector", "design_rationale": "Initial design hypothesis.",
        "metrics": {"valid": 0.0, "combined_score": 0.0}}


def test_large_feedback_survives_initialization_reuse_and_refresh(tmp_path, monkeypatch):
    feedback = "Measured validation facts. " * 300  # Deliberately above the former 4 KB cap.
    config, calls, _ = setup_ensemble(monkeypatch, [f"```python\n{INITIAL}```"])
    class Evaluator:
        def evaluate(self, code, seeds):
            return {"combined_score": .3, "feature_count": 1}, {"feedback": feedback}
    first = asyncio.run(initialization.initialize(config, Evaluator(), tmp_path / "first", [42],
                                                  problem=PROBLEM, feedback_max_bytes=12_000))
    assert first[3] == {"feedback": feedback}
    monkeypatch.setattr(initialization, "LLMEnsemble", None)
    reused = initialization.reuse(tmp_path / "first", Evaluator(), tmp_path / "reused", [42], feedback_max_bytes=12_000)
    assert reused[3] == first[3] and len(calls) == 1
    database = ProgramDatabase(DatabaseConfig(feature_dimensions=["feature_count"]))
    database.add(Program(id="source", code=INITIAL, metrics=first[1], artifacts_json=json.dumps(first[3])))
    refresh_population(database, Evaluator(), [43], feedback_max_bytes=12_000)
    assert database.get_artifacts("source") == {"feedback": feedback}


def test_initialization_budget_exhausted_without_fallback(tmp_path, monkeypatch):
    config, calls, closed = setup_ensemble(monkeypatch, ["invalid", "invalid"])
    with pytest.raises(RuntimeError, match="evolution was not started"):
        asyncio.run(initialization.initialize(config, None, tmp_path / "init", [42], problem=PROBLEM, max_attempts=2))
    assert len(calls) == 2 and closed == [True]
    assert not (tmp_path / "init/initial_policy.py").exists()


def test_infrastructure_error_not_treated_as_candidate_failure(tmp_path, monkeypatch):
    config, calls, closed = setup_ensemble(monkeypatch, [f"```python\n{INITIAL}```"])
    class Evaluator:
        def evaluate(self, *args):
            raise RuntimeError("model unavailable")
    with pytest.raises(RuntimeError, match="model unavailable"):
        asyncio.run(initialization.initialize(config, Evaluator(), tmp_path / "init", [42], problem=PROBLEM))
    assert len(calls) == 1 and closed == [True]
    assert not (tmp_path / "init/initial_policy.py").exists()


def test_reuse_rescores_shared_start_without_inference(tmp_path, monkeypatch):
    monkeypatch.setattr(initialization, "LLMEnsemble", None)  # any inference attempt fails
    source = tmp_path / "source"
    source.mkdir()
    (source / "initial_policy.py").write_text(INITIAL)
    (source / "result_1.json").write_text(json.dumps({"valid": False, "design_rationale": "Rejected."}))
    (source / "result_2.json").write_text(json.dumps({
        "valid": True, "code_sha256": digest(INITIAL),
        "metrics": {"combined_score": 0.3}, "design_rationale": "Shared hypothesis."}))
    class Evaluator:
        def evaluate(self, code, seeds):
            assert code == INITIAL and seeds == [42]
            return {"combined_score": 0.3, "feature_count": 1}, {"evaluation": "private"}

    code, metrics, metadata, artifacts = initialization.reuse(source, Evaluator(), tmp_path / "init", [42])
    assert code == INITIAL and metrics["combined_score"] == 0.3 and artifacts == {}
    assert metadata == {"design_rationale": "Shared hypothesis."}
    saved = json.loads((tmp_path / "init/result_reused.json").read_text())
    assert saved["reused_from"] == str(source.resolve()) and saved["source_metrics"] == {"combined_score": 0.3}
    assert (tmp_path / "init/initial_policy.py").read_text() == INITIAL
    (source / "initial_policy.py").write_text(INITIAL + "# edited\n")
    with pytest.raises(ValueError, match="exactly one valid result"):
        initialization.reuse(source, Evaluator(), tmp_path / "other", [42])
