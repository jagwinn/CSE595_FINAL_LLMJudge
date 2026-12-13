"""The OpenEvolve callback: candidate faults score zero, infrastructure faults abort."""
import json
from types import SimpleNamespace

import pytest

from evolve_harness import evaluator
from evolve_harness.problem import load_problem
from evolve_harness.prompts import FEEDBACK_MAX_BYTES
from evolve_harness.search import admit_evaluated, admit_valid
from harness_offline import SPEC

SETTINGS = {"toy_points": 120, "toy_workers": 2}


def context(tmp_path, monkeypatch, instance=None):
    path = tmp_path / "context.json"
    path.write_text(json.dumps({"problem": SPEC, "settings": SETTINGS, "seeds": [42],
                                "provenance": load_problem(SPEC).provenance(SETTINGS),
                                "evidence": str(tmp_path / "evidence")}))
    monkeypatch.setenv(evaluator.CONTEXT_ENV, str(path))
    monkeypatch.setattr(evaluator, "_CONTEXT", path if instance else None)
    monkeypatch.setattr(evaluator, "_EVALUATOR", instance)
    return tmp_path / "policy.py"


@pytest.mark.parametrize("code", [
    "def broken(",
    "def features(x): raise RuntimeError('bad implementation')",
    "def features(x): return ['bad'], [float('nan')]",
    "def features(x): return ['a'], [1, 2]",
])
def test_failed_candidate_is_scored_zero_and_ineligible(tmp_path, monkeypatch, code):
    program = context(tmp_path, monkeypatch)
    program.write_text(code)
    result = evaluator.evaluate(program)
    assert result.metrics == {"valid": 0.0, "combined_score": 0.0}
    assert not admit_valid(None, SimpleNamespace(metrics=result.metrics), 0)
    assert admit_evaluated(None, SimpleNamespace(metrics=result.metrics), 0) is False
    assert not (tmp_path / "FATAL.json").exists()
    assert result.artifacts["validity"] and "bad implementation" not in str(result.artifacts)


def test_valid_candidate_carries_round_tags(tmp_path, monkeypatch):
    program = context(tmp_path, monkeypatch)
    settings = json.loads((tmp_path / "context.json").read_text())
    (tmp_path / "context.json").write_text(json.dumps({**settings, "fitness_epoch": 3}))
    program.write_text("def features(x):\n    return ['x', 'x2'], [x, x * x]\n")
    metrics = evaluator.evaluate(program).metrics
    assert metrics["valid"] == 1.0 and metrics["combined_score"] > .5 and metrics["feature_count"] == 2
    assert (metrics["fitness_epoch"], metrics["fitness_is_stale"]) == (3, 0.0)


@pytest.mark.parametrize("budget", [FEEDBACK_MAX_BYTES, 12_000])
def test_valid_candidate_problem_feedback_becomes_a_bounded_artifact(tmp_path, monkeypatch, budget):
    class Instance:
        def evaluate(self, code, seeds):
            return {"combined_score": .4, "feature_count": 1}, {"evaluation": "key", "feedback": "facts " * 2000}
    def factory(problem, *args, **kwargs):
        assert problem.feedback_max_bytes == budget
        return Instance()
    monkeypatch.setattr(type(load_problem(SPEC)), "make_evaluator", factory)
    program = context(tmp_path, monkeypatch)
    path = tmp_path / "context.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "feedback_max_bytes": budget}))
    program.write_text("def features(x):\n    return ['x'], [x]\n")
    result = evaluator.evaluate(program)
    assert result.metrics["valid"] == 1.0 and set(result.artifacts) == {"feedback", "evaluation_attempt"}
    assert len(result.artifacts["feedback"].encode()) <= budget
    assert load_problem(SPEC).feedback_max_bytes == FEEDBACK_MAX_BYTES  # Run binding does not mutate the singleton.
    if budget == 12_000:
        assert result.artifacts["feedback"] == "facts " * 2000
    attempt = tmp_path / "evaluation_attempts" / result.artifacts["evaluation_attempt"]
    saved = json.loads((attempt / "outcome.json").read_text())
    assert saved["result"]["details"]["feedback"] == "facts " * 2000  # private record is not the prompt excerpt


@pytest.mark.parametrize("metrics", [
    {"error": 0.0, "timeout": True}, {"error": 0.0}, {},
    {"valid": 1.0, "combined_score": float("nan")},
])
def test_upstream_failure_fallbacks_are_fatal_not_candidate_rejections(metrics):
    with pytest.raises(RuntimeError, match="Trusted evaluator"):
        admit_evaluated(None, SimpleNamespace(metrics=metrics), 0)
    assert admit_evaluated(None, SimpleNamespace(metrics={"valid": 1.0, "combined_score": .45}), 0) is True


def test_infrastructure_error_aborts_instead_of_zero_fitness(tmp_path, monkeypatch):
    calls = []
    class Broken:
        def evaluate(self, source, seeds):
            calls.append((source, tuple(seeds)))
            raise RuntimeError("GPU unavailable")
    program = context(tmp_path, monkeypatch, Broken())
    program.write_text("irrelevant")
    with pytest.raises(RuntimeError, match="GPU unavailable"):
        evaluator.evaluate(program)
    assert calls == [("irrelevant", (42,))] * 3
    assert len(list((tmp_path / "evaluation_attempts").glob("*/outcome.json"))) == 3
    assert (tmp_path / "FATAL.json").exists()
    failure = json.loads((tmp_path / "infrastructure_failure/failure.json").read_text())
    assert failure["exception_type"] == "RuntimeError" and failure["reason"] == "GPU unavailable"


def test_infrastructure_retries_same_code_and_seeds_then_recovers(tmp_path, monkeypatch):
    calls = []
    class Transient:
        def evaluate(self, code, seeds):
            calls.append((code, tuple(seeds)))
            assert not (tmp_path / 'FATAL.json').exists()
            if len(calls) < 3:
                raise ConnectionError('temporary transport failure')
            return {'combined_score': .4}, {'evaluation': 'successful-invocation'}
    program = context(tmp_path, monkeypatch, Transient())
    program.write_text('same candidate')
    result = evaluator.evaluate(program)
    assert result.metrics['combined_score'] == .4 and result.metrics['valid'] == 1
    assert calls == [('same candidate', (42,))] * 3
    requests = [json.loads(p.read_text()) for p in (tmp_path / 'evaluation_attempts').glob('*/request.json')]
    requests.sort(key=lambda r: r['context']['infrastructure_attempt'])
    assert [r['context']['infrastructure_max_attempts'] for r in requests] == [3, 3, 3]
    assert [r['context']['retry_of'] for r in requests] == [None, requests[0]['attempt_id'], requests[1]['attempt_id']]
    assert not (tmp_path / 'FATAL.json').exists()


def test_problem_data_drift_is_fatal(tmp_path, monkeypatch):
    program = context(tmp_path, monkeypatch)
    settings = json.loads((tmp_path / "context.json").read_text())
    (tmp_path / "context.json").write_text(json.dumps({**settings, "provenance": {"data_sha256": "old"}}))
    program.write_text("def features(x):\n    return ['x'], [x]\n")
    with pytest.raises(RuntimeError, match="changed during search"):
        evaluator.evaluate(program)
    assert (tmp_path / "FATAL.json").exists()
