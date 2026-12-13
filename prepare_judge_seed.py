"""Evaluate the exact fixed judge_prompt.txt as a reusable OpenEvolve start.

Run with the local Ollama server running, from the project root.
Creates a valid initialization directory for evolve_harness --initial-from.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from evolve_harness.records import digest, save_json
from llm_judge.problem import JudgeEvaluator, read_records


def candidate_source(instruction: str) -> str:
    """Wrap the baseline text exactly; only the wrapper is Python syntax."""
    instruction = instruction.strip()
    if not 30 <= len(instruction) <= 1600:
        raise ValueError("Baseline instruction must be 30 to 1600 characters")
    code = "def judge_instruction():\n    return " + repr(instruction) + "\n"
    if len(code.encode("utf-8")) > 6000:
        raise ValueError("Candidate source exceeds the 6000-byte limit")
    return code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="judge_prompt.txt")
    parser.add_argument("--data", default="data/dev.jsonl")
    parser.add_argument("--model", default="qwen2.5:7b-instruct")
    parser.add_argument("--turn", type=int, choices=(1, 2), default=1)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.pairs <= 0:
        parser.error("--pairs must be positive")
    if args.output.exists():
        parser.error(f"Refusing to overwrite an existing initialization: {args.output}")

    prompt = Path(args.prompt).read_text(encoding="utf-8").strip()
    code = candidate_source(prompt)
    records = read_records(args.data, args.turn)
    args.output.mkdir(parents=True, exist_ok=False)
    evaluator = JudgeEvaluator(records, args.model, args.output / "evidence", max_pairs=args.pairs)

    # This genuinely evaluates the baseline; no fabricated initial score.
    metrics, details = evaluator.evaluate(code, ("baseline_seed",))

    (args.output / "initial_policy.py").write_text(code, encoding="utf-8")
    save_json(args.output / "result_1.json", {
        "valid": True,
        "metrics": metrics,
        "evaluation": details.get("evaluation"),
        "code_sha256": digest(code),
        "design_rationale": "Fixed original human-written baseline prompt; seed for evolution.",
        "baseline_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    })
    print("Seed created:", args.output)
    print("Initial score:", metrics)
    print("Initial program:", args.output / "initial_policy.py")


if __name__ == "__main__":
    main()
