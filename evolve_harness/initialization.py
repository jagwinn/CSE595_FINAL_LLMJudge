"""Generate the first parent from the problem's API contract, without a seed program."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re

from openevolve.llm.ensemble import LLMEnsemble

from evolve_harness.evaluator import INVALID_SCORE
from evolve_harness.problem import InvalidCandidate
from evolve_harness.prompts import FEEDBACK_MAX_BYTES, feedback_artifacts
from evolve_harness.rationale import RATIONALE_REQUEST, bounded_rationale, extract_rationale
from evolve_harness.records import digest, save_json


def initial_request(problem):
    return problem.initial_request().rstrip("\n") + "\n\n" + RATIONALE_REQUEST


def parse_module(response, *, entrypoint, max_bytes):
    # Leave bounded room for fences/prose without imposing a smaller source cap.
    if not isinstance(response, str) or len(response.encode()) > 2 * max_bytes:
        raise InvalidCandidate("Initialization response is absent or too large")
    blocks = re.findall(r"```python\s*\n(.*?)```", response, flags=re.DOTALL)
    if len(blocks) != 1:
        raise InvalidCandidate("Return exactly one complete Python fenced block")
    code = blocks[0].strip() + "\n"
    if len(code.encode()) > max_bytes:
        raise InvalidCandidate(f"Program exceeds the {max_bytes}-byte source limit")
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        raise InvalidCandidate("The generated module is not valid Python syntax") from None
    name = entrypoint.split("(", 1)[0]
    if not any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body):
        raise InvalidCandidate(f"Define a top-level {entrypoint} function")
    # Parsing is not a sandbox: execution happens only inside the evaluator's boundary.
    return code


async def initialize(config, evaluator, directory, seeds, *, problem, max_attempts=3, feedback_max_bytes=None):
    """Accept the first valid program, even below reference fitness. Bound repairs.

    No invalid program is inserted into OpenEvolve. Model or evaluator
    infrastructure errors propagate; only candidate validity failures are repaired.
    """
    if max_attempts < 1:
        raise ValueError("Initialization attempts must be positive")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    ensemble = LLMEnsemble(config.llm.models)
    messages = [{"role": "user", "content": initial_request(problem)}]
    noun = problem.candidate_noun
    try:
        for attempt in range(1, max_attempts + 1):
            response = await ensemble.generate_with_context(
                system_message=config.prompt.system_message, messages=messages,
            )
            # This transcript contains only the API contract, LM code and coarse
            # validity feedback: no data rows, predictions, IDs or labels.
            save_json(directory / f"attempt_{attempt}.json", {
                "messages": messages, "response": response,
                "usage": ensemble.last_usage,
            })
            rationale = extract_rationale(response)
            try:
                code = parse_module(response, entrypoint=problem.entrypoint, max_bytes=problem.max_source_bytes)
                metrics, details = evaluator.evaluate(code, seeds)
            except InvalidCandidate as error:
                reason = str(error)
                save_json(directory / f"result_{attempt}.json", {
                    "valid": False, "reason": reason, "design_rationale": rationale,
                    **({"evaluation_attempt": error.evaluation_attempt} if hasattr(error, "evaluation_attempt") else {}),
                    "metrics": {"valid": 0.0, "combined_score": INVALID_SCORE},
                })
                messages.extend([
                    {"role": "assistant", "content": response},
                    {"role": "user", "content": f"Invalid {noun}: {reason}. Score: 0; ineligible as a parent. Repair it and return a fresh design rationale followed by the complete module."},
                ])
                continue
            save_json(directory / f"result_{attempt}.json", {
                "valid": True, "metrics": metrics, "evaluation": details.get("evaluation"),
                "evaluation_attempt": details.get("evaluation_attempt"),
                "code_sha256": digest(code), "design_rationale": rationale,
            })
            (directory / "initial_policy.py").write_text(code)
            return code, metrics, {"design_rationale": rationale}, feedback_artifacts(
                details, max_bytes=problem.feedback_max_bytes if feedback_max_bytes is None else feedback_max_bytes)
    finally:
        for model in ensemble.models:
            client = getattr(model, "client", None)
            if client is not None:
                client.close()
    raise RuntimeError(f"No valid initial {noun} after {max_attempts} attempts; evolution was not started")


def reuse(source, evaluator, directory, seeds, *, feedback_max_bytes=FEEDBACK_MAX_BYTES):
    """Re-score a prior valid initialization without inference, keeping its note.

    Lets independent arms share one start; the source directory is only read.
    """
    source, directory = Path(source), Path(directory)
    code = (source / "initial_policy.py").read_text()
    accepted = [result for path in sorted(source.glob("result_*.json"))
                if (result := json.loads(path.read_text())).get("valid") and result.get("code_sha256") == digest(code)]
    if len(accepted) != 1:
        raise ValueError("Source initialization must contain exactly one valid result for its policy")
    rationale = bounded_rationale(accepted[0].get("design_rationale"))
    metrics, details = evaluator.evaluate(code, seeds)
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / "result_reused.json", {
        "valid": True, "metrics": metrics, "evaluation": details.get("evaluation"),
        "evaluation_attempt": details.get("evaluation_attempt"),
        "code_sha256": digest(code), "design_rationale": rationale,
        "reused_from": str(source.resolve()), "source_metrics": accepted[0]["metrics"],
    })
    (directory / "initial_policy.py").write_text(code)
    return code, metrics, {"design_rationale": rationale}, feedback_artifacts(details, max_bytes=feedback_max_bytes)
