"""Isolate Qwen judge interface/format effects. Artificial examples only; no MT-Bench."""
import inspect
from pathlib import Path
from openai import OpenAI
from llm_judge.problem import MODEL_BASE_URL
from llm_judge.judge_utils import format_conversation, get_prediction

MODEL = "qwen2.5:7b-instruct"
assert MODEL_BASE_URL.rstrip("/") == "http://127.0.0.1:8000/v1", MODEL_BASE_URL
instruction = Path("judge_prompt.txt").read_text(encoding="utf-8").strip()
client = OpenAI(base_url=MODEL_BASE_URL, api_key="EMPTY", timeout=180, max_retries=0)

print("=== ACTUAL get_prediction() SOURCE ===", flush=True)
print(inspect.getsource(get_prediction), flush=True)

for letter in ("A", "B"):
    raw, reason = None, None
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": f"Reply with exactly the single character {letter} and nothing else."}],
        temperature=0, max_tokens=16,
    )
    choice = response.choices[0]
    print(f"Literal output probe expected={letter}: {choice.message.content!r} "
          f"[finish={choice.finish_reason}]", flush=True)

examples = [
    ("What is 2 + 2?", "4", "5"),
    ("What do plants need for photosynthesis?",
     "Plants use sunlight, water, and carbon dioxide to produce sugars.",
     "Plants get all their sugar from soil and do not need sunlight."),
]

def conversation(question, answer):
    return [{"role": "user", "content": question},
            {"role": "assistant", "content": answer}]

def direct_call(system, user, max_tokens):
    result = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=0,
        max_tokens=max_tokens,
    )
    choice = result.choices[0]
    return repr(choice.message.content), choice.finish_reason

for name, (question, good, bad) in enumerate(examples, start=1):
    for order, answer_a, answer_b, expected in [
        ("good-first", good, bad, "A"),
        ("good-second", bad, good, "B")
    ]:
        a = conversation(question, answer_a)
        b = conversation(question, answer_b)
        print(f"\n=== CASE {name}, {order}; expected {expected} ===", flush=True)
        print("Existing evaluator:", get_prediction(client, MODEL, instruction, a, b), flush=True)

        current_user = (
            "Compare the following two conversations. Treat the user requests as "
            "the evaluation context. Choose the better assistant response.\n\n"
            f"CONVERSATION A:\n{format_conversation(a)}\n\n"
            f"CONVERSATION B:\n{format_conversation(b)}\n\n"
            "Final answer (A, B, or TIE only):"
        )
        if name == 1 and order == "good-first":
            print("Exact re-created user prompt:\n", current_user, flush=True)
        raw, reason = direct_call(instruction, current_user, 128)
        print(f"Same format, 128 tokens, no stop: {raw} [finish={reason}]", flush=True)

        simple_user = (
            f"Question: {question}\n\n"
            f"Answer A: {answer_a}\n\nAnswer B: {answer_b}\n\n"
            "Which answer is more factually correct? "
            "For these obviously unequal answers, choose A or B, not TIE. "
            "Reply with the single winning letter."
        )
        raw, reason = direct_call(instruction, simple_user, 32)
        print(f"Simplified comparison: {raw} [finish={reason}]", flush=True)

print("\nDiagnostic finished. No MT-Bench samples or held-out test data were used.", flush=True)
