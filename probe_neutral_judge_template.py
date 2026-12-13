"""Development-only probe: current vs neutral fixed judge user template.

Run on Great Lakes with local Ollama. Neither changes judge_utils.py nor evolves
system instructions; baseline system instruction is read unchanged from disk.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import random

from openai import OpenAI
from llm_judge.problem import MODEL_BASE_URL, read_records
from llm_judge.judge_utils import flip, format_conversation, get_prediction, parse_label

MODEL = "qwen2.5:7b-instruct"
N = 30
SEED = 2026


def neutral_user(a, b):
    """Same conversation layout; explicit but criterion-neutral label mapping."""
    return (
        "Compare the following two conversations. Treat the user requests as "
        "the evaluation context. Choose the better assistant response.\n\n"
        f"CONVERSATION A:\n{format_conversation(a)}\n\n"
        f"CONVERSATION B:\n{format_conversation(b)}\n\n"
        "Which assistant response is better overall? "
        "Return A if response A is better, B if response B is better, "
        "or TIE if the responses are equally good. "
        "Output exactly one label: A, B, or TIE."
    )


def neutral_prediction(client, instruction, a, b):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": instruction},
            {"role": "user", "content": neutral_user(a, b)},
        ],
        temperature=0,
        max_tokens=16,
        stop=["\n"],
    )
    return parse_label(response.choices[0].message.content)


def summarize(rows):
    n = len(rows)
    decisions = [r for r in rows if r["ab"] in ("A", "B") or r["ba"] in ("A", "B")]
    def consistent(r):
        return r["ab"] in ("A", "B", "TIE") and r["ab"] == flip(r["ba"])
    return {
        "pairs": n,
        "AB_accuracy": round(sum(r["ab"] == r["human"] for r in rows) / n, 4),
        "BA_accuracy": round(sum(r["ba"] == flip(r["human"]) for r in rows) / n, 4),
        "swap_consistency": round(sum(consistent(r) for r in rows) / n, 4),
        "decisive_swap_consistency": (
            round(sum(consistent(r) for r in decisions) / len(decisions), 4)
            if decisions else None
        ),
        "both_TIE": sum(r["ab"] == r["ba"] == "TIE" for r in rows),
        "AB_labels": dict(Counter(r["ab"] for r in rows)),
        "BA_labels": dict(Counter(r["ba"] for r in rows)),
    }


def main():
    assert MODEL_BASE_URL.rstrip("/") == "http://127.0.0.1:8000/v1", MODEL_BASE_URL
    instruction = Path("judge_prompt.txt").read_text(encoding="utf-8").strip()
    prompt_sha256 = hashlib.sha256(instruction.encode()).hexdigest()
    records = read_records("data/dev.jsonl", turn=1)
    indices = random.Random(SEED).sample(range(len(records)), min(N, len(records)))
    sample = [records[i] for i in indices]
    if not all(len(r["conversation_a"]) == len(r["conversation_b"]) == 2 for r in sample):
        raise ValueError("First-turn records still contain extra messages")
    client = OpenAI(base_url=MODEL_BASE_URL, api_key="EMPTY", timeout=180, max_retries=0)

    print("Local Qwen judge interface probe (no changes to project files)", flush=True)
    print(f"Development pairs: {len(sample)}; seed={SEED}; validation/test not accessed", flush=True)
    print(f"Original judge_prompt.txt SHA256: {prompt_sha256}", flush=True)
    print("Human labels:", dict(Counter(r["winner"] for r in sample)), flush=True)
    print("Settings: temperature=0, max_tokens=16, stop=['\\n']", flush=True)
    results = {}

    for name in ("current", "neutral"):
        print(f"\n=== {name.upper()} template, original system prompt ===", flush=True)
        rows = []
        for idx, rec in zip(indices, sample):
            a, b = rec["conversation_a"], rec["conversation_b"]
            if name == "current":
                ab = get_prediction(client, MODEL, instruction, a, b)
                ba = get_prediction(client, MODEL, instruction, b, a)
            else:
                ab = neutral_prediction(client, instruction, a, b)
                ba = neutral_prediction(client, instruction, b, a)
            rows.append({
                "index": idx, "question_id": rec["question_id"],
                "human": rec["winner"], "ab": ab, "ba": ba,
            })
        metrics = summarize(rows)
        results[name] = {"metrics": metrics, "rows": rows}
        print(json.dumps(metrics, indent=2), flush=True)

    artificial = [
        ("Arithmetic", "What is 2 + 2?", "4", "5"),
        ("Photosynthesis", "What do plants need for photosynthesis?",
         "Plants use sunlight, water, and carbon dioxide to make sugars.",
         "Plants get all their sugar from soil and need no sunlight."),
    ]
    print("\n=== NEUTRAL artificial sanity checks ===", flush=True)
    synthetic = []
    for case, question, good, bad in artificial:
        for order, answer_a, answer_b, expected in (
            ("good-first", good, bad, "A"),
            ("good-second", bad, good, "B"),
        ):
            a = [{"role": "user", "content": question},
                 {"role": "assistant", "content": answer_a}]
            b = [{"role": "user", "content": question},
                 {"role": "assistant", "content": answer_b}]
            got = neutral_prediction(client, instruction, a, b)
            synthetic.append({"case": case, "order": order, "expected": expected, "got": got})
            print(f"{case}, {order}: expected={expected}, got={got}", flush=True)
    n_right = sum(r["expected"] == r["got"] for r in synthetic)
    print(f"Artificial correct: {n_right}/{len(synthetic)}", flush=True)

    output = Path("results") / f"neutral_template_probe_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "seed": SEED, "n": len(sample), "prompt_sha256": prompt_sha256,
        "results": results, "artificial": synthetic,
    }, indent=2) + "\n", encoding="utf-8")
    print("\nSaved:", output, flush=True)
    print("No evaluation code, original prompt, or held-out test data were changed.", flush=True)


if __name__ == "__main__":
    main()
