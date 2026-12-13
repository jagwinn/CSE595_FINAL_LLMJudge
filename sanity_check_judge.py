"""Small local-model label/position sanity check; uses no MT-Bench data."""
from pathlib import Path
from openai import OpenAI
from llm_judge.problem import MODEL_BASE_URL
from llm_judge.judge_utils import get_prediction

MODEL = "qwen2.5:7b-instruct"
assert MODEL_BASE_URL == "http://127.0.0.1:8000/v1", MODEL_BASE_URL
instruction = Path("judge_prompt.txt").read_text(encoding="utf-8").strip()
client = OpenAI(base_url=MODEL_BASE_URL, api_key="EMPTY", timeout=180, max_retries=0)

cases = [
    (
        "What is 2 + 2?",
        "4.",
        "5.",
    ),
    (
        "Briefly explain photosynthesis.",
        "Plants use sunlight to turn water and carbon dioxide into sugars, releasing oxygen.",
        "Photosynthesis is when plants obtain all their sugar directly from soil and do not need sunlight.",
    ),
]

for i, (question, better, worse) in enumerate(cases, start=1):
    good = [{"role": "user", "content": question}, {"role": "assistant", "content": better}]
    bad = [{"role": "user", "content": question}, {"role": "assistant", "content": worse}]
    print(f"\nCase {i}: {question}", flush=True)
    print("  Expected label when better answer is A: A", flush=True)
    ab = get_prediction(client, MODEL, instruction, good, bad)
    print(f"  Observed A=better, B=worse: {ab}", flush=True)
    print("  Expected label when better answer is B: B", flush=True)
    ba = get_prediction(client, MODEL, instruction, bad, good)
    print(f"  Observed A=worse, B=better: {ba}", flush=True)
    print(f"  Both correct: {ab == 'A' and ba == 'B'}", flush=True)

print("\nArtificial sanity check complete. No development, validation, or test data used.", flush=True)
