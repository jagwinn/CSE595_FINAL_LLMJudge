"""Compare baseline/evolved judging prompts and A/B order bias on development data only."""
import ast
from collections import Counter
import json
import os
from pathlib import Path
import random

from openai import OpenAI
from llm_judge.problem import MODEL_BASE_URL, read_records
from llm_judge.judge_utils import flip, get_prediction

MODEL = "qwen2.5:7b-instruct"
N = 30
RANDOM_SEED = 2026
SELECTED = "runs/judge-ollama-66447813/selected_policy.py"


def load_instruction_from_source(path):
    """Read the literal instruction string without executing candidate source."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
    fn = tree.body[0]
    assert fn.name == "judge_instruction" and len(fn.body) == 1
    assert isinstance(fn.body[0], ast.Return)
    value = ast.literal_eval(fn.body[0].value)
    assert isinstance(value, str)
    return value


def main():
    assert MODEL_BASE_URL == "http://127.0.0.1:8000/v1", MODEL_BASE_URL
    records = read_records("data/dev.jsonl", turn=1)
    sample_ids = random.Random(RANDOM_SEED).sample(range(len(records)), min(N, len(records)))
    sample = [records[i] for i in sample_ids]
    assert all(len(r["conversation_a"]) == len(r["conversation_b"]) == 2 for r in sample)

    prompts = {
        "original": Path("judge_prompt.txt").read_text(encoding="utf-8").strip(),
        "evolved": load_instruction_from_source(SELECTED),
    }
    client = OpenAI(base_url=MODEL_BASE_URL, api_key="EMPTY", timeout=180, max_retries=0)
    results = {}

    print(f"Sample: {len(sample)} development pairs; seed={RANDOM_SEED}; no val/test data", flush=True)
    print("Human labels:", dict(Counter(r["winner"] for r in sample)), flush=True)
    for name, instruction in prompts.items():
        rows = []
        for i, rec in enumerate(sample):
            a, b, human = rec["conversation_a"], rec["conversation_b"], rec["winner"]
            ab = get_prediction(client, MODEL, instruction, a, b)
            ba = get_prediction(client, MODEL, instruction, b, a)
            rows.append({"sample_index": sample_ids[i], "question_id": rec["question_id"],
                         "human": human, "AB": ab, "BA": ba,
                         "AB_correct": int(ab == human),
                         "BA_correct": int(ba == flip(human)),
                         "swap_consistent": int(ab == flip(ba))})
        n = len(rows)
        decisive = [r for r in rows if r["AB"] != "TIE" or r["BA"] != "TIE"]
        stats = {
            "AB_accuracy": sum(r["AB_correct"] for r in rows) / n,
            "BA_accuracy": sum(r["BA_correct"] for r in rows) / n,
            "swap_consistency": sum(r["swap_consistent"] for r in rows) / n,
            "both_TIE": sum(r["AB"] == r["BA"] == "TIE" for r in rows),
            "decisive_swap_consistency": (
                sum(r["swap_consistent"] for r in decisive) / len(decisive)
                if decisive else None
            ),
            "AB_labels": dict(Counter(r["AB"] for r in rows)),
            "BA_labels": dict(Counter(r["BA"] for r in rows)),
        }
        results[name] = {"stats": stats, "rows": rows}
        print(f"\n{name.upper()}:", json.dumps(stats, indent=2), flush=True)

    old = results["original"]["rows"]
    new = results["evolved"]["rows"]
    print("\nOn the identical A/B-order examples:", flush=True)
    print("Evolved correct, original wrong:", sum(n["AB_correct"] and not o["AB_correct"] for o, n in zip(old, new)), flush=True)
    print("Original correct, evolved wrong:", sum(o["AB_correct"] and not n["AB_correct"] for o, n in zip(old, new)), flush=True)

    output = Path("results") / f"judge_bias_diagnostic_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"sample_seed": RANDOM_SEED, "sample_size": len(sample),
                                  "selected_file": SELECTED, "results": results}, indent=2) + "\n")
    print(f"\nSaved details: {output}", flush=True)


if __name__ == "__main__":
    main()
