"""Small 2x2 ablation of judge user-message layout and decision wording.

Uses two artificial, unambiguous examples, in both response orders.
No MT-Bench, validation or test records. Does not edit existing judge code.
"""
from pathlib import Path
from openai import OpenAI
from llm_judge.problem import MODEL_BASE_URL
from llm_judge.judge_utils import format_conversation, parse_label

MODEL = "qwen2.5:7b-instruct"
assert MODEL_BASE_URL.rstrip("/") == "http://127.0.0.1:8000/v1", MODEL_BASE_URL
instruction = Path("judge_prompt.txt").read_text(encoding="utf-8").strip()
client = OpenAI(base_url=MODEL_BASE_URL, api_key="EMPTY", timeout=180, max_retries=0)

examples = [
    ("Arithmetic", "What is 2 + 2?", "4", "5"),
    ("Photosynthesis", "What do plants need for photosynthesis?",
     "Plants use sunlight, water, and carbon dioxide to produce sugars.",
     "Plants get all their sugar from soil and do not need sunlight."),
]


def as_conversation(question, answer):
    return [{"role": "user", "content": question},
            {"role": "assistant", "content": answer}]


def make_user(layout, directive, question, answer_a, answer_b):
    if layout == "current":
        a = as_conversation(question, answer_a)
        b = as_conversation(question, answer_b)
        body = (
            "Compare the following two conversations. Treat the user requests as "
            "the evaluation context. Choose the better assistant response.\n\n"
            f"CONVERSATION A:\n{format_conversation(a)}\n\n"
            f"CONVERSATION B:\n{format_conversation(b)}\n\n"
        )
    else:
        body = f"Question: {question}\n\nAnswer A: {answer_a}\n\nAnswer B: {answer_b}\n\n"
    if directive == "current":
        ending = "Final answer (A, B, or TIE only):"
    else:
        ending = (
            "Which answer is more factually correct? "
            "For these obviously unequal answers, choose A or B, not TIE. "
            "Reply with the single winning letter."
        )
    return body + ending


print("Comparing layouts and decision wording with fixed system prompt and generation settings.", flush=True)
print("Settings: temperature=0, max_tokens=16, stop=['\\n']", flush=True)
print("No MT-Bench examples; 2 questions x 2 orders per variant.\n", flush=True)

for layout in ("current", "simple"):
    for directive in ("current", "explicit"):
        correct = 0
        counts = {"A": 0, "B": 0, "TIE": 0, "INVALID": 0}
        print(f"=== layout={layout}, directive={directive} ===", flush=True)
        for case, question, good, bad in examples:
            for order, a, b, expected in (
                ("good-first", good, bad, "A"),
                ("good-second", bad, good, "B"),
            ):
                user = make_user(layout, directive, question, a, b)
                completion = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "system", "content": instruction},
                              {"role": "user", "content": user}],
                    temperature=0, max_tokens=16, stop=["\n"],
                )
                raw = completion.choices[0].message.content or ""
                label = parse_label(raw)
                counts[label] = counts.get(label, 0) + 1
                correct += (label == expected)
                print(f"  {case}, {order}: expected={expected}, got={label}, raw={raw!r}", flush=True)
        print(f"  CORRECT: {correct}/4 | output counts: {counts}\n", flush=True)

print("Finished. Original judge prompt and evaluator were not modified.", flush=True)
