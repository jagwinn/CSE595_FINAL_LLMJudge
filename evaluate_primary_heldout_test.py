"""One-time paired held-out MT-Bench test for the FROZEN 20-proposal run.

Original system prompt vs. OpenEvolve-selected system prompt on identical
corrected first-turn test comparisons, using the existing fixed judge utility.
No prompting, model selection, or evaluation code is modified by this script.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re

from openai import OpenAI
from llm_judge.problem import MODEL_BASE_URL, read_records
from llm_judge.judge_utils import evaluate_prompt, get_prediction

RUN_ID = '66454087'  # 20-proposal run selected BEFORE examining test data
RUN = Path('runs') / f'judge-ollama-{RUN_ID}'
BASE_PROMPT = Path('judge_prompt.txt')
SELECTED_CODE = RUN / 'selected_policy.py'
TEST_DATA = Path('data/test.jsonl')
MODEL = 'qwen2.5:7b-instruct'
ORIGINAL_PROMPT_SHA256 = 'f184189af861920612cdad0479e94caca6e708740cfc2940680c0b0a396f07e0'
REPORT = Path('results') / f'final_paired_test_{RUN_ID}.json'
STARTED = Path('results') / f'final_paired_test_{RUN_ID}.started'


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_single_literal_instruction(code: str) -> str:
    """Parse candidate as a literal return, NEVER execute candidate Python."""
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise RuntimeError('Selected policy must contain only one function definition.')
    fn = tree.body[0]
    if fn.name != 'judge_instruction' or fn.args.args or fn.args.kwonlyargs or fn.decorator_list:
        raise RuntimeError('Unexpected judge_instruction signature or decorators.')
    if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return):
        raise RuntimeError('Selected policy must return a single literal string.')
    expr = fn.body[0].value
    if not isinstance(expr, ast.Constant) or not isinstance(expr.value, str):
        raise RuntimeError('Selected policy does not return a literal string.')
    return expr.value


def percentile(sorted_values, p):
    x = (len(sorted_values) - 1) * p
    lo = int(math.floor(x))
    hi = int(math.ceil(x))
    return sorted_values[lo] * (hi - x) + sorted_values[hi] * (x - lo) if lo != hi else sorted_values[lo]


def bootstrap_paired_ci(baseline_correct, evolved_correct, reps=20000):
    deltas = [int(e) - int(b) for b, e in zip(baseline_correct, evolved_correct)]
    rng = random.Random(2026)
    n = len(deltas)
    values = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [percentile(values, 0.025), percentile(values, 0.975)]


def exact_mcnemar_pvalue(base_only, evolve_only):
    """Two-sided exact binomial test conditional on discordant pairs."""
    n = base_only + evolve_only
    if n == 0:
        return 1.0
    k = min(base_only, evolve_only)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def main():
    # Preflight: all conditions must be checked BEFORE using any test labels.
    if MODEL_BASE_URL.rstrip('/') != 'http://127.0.0.1:8000/v1':
        raise RuntimeError(f'Unexpected model API: {MODEL_BASE_URL}')
    manifest_path = RUN / 'manifest.json'
    selection_path = RUN / 'selection.json'
    for path in (BASE_PROMPT, TEST_DATA, SELECTED_CODE, manifest_path, selection_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    if selection.get('kind') != 'candidate' or selection.get('outer_evaluated') is not False:
        raise RuntimeError('Expected a selected candidate with no prior outer test evaluation.')
    if selection['manifest_sha256'] != sha_file(manifest_path):
        raise RuntimeError('Saved selection does not match the run manifest.')
    settings = manifest['problem_settings']
    if settings['judge_turn'] != 1 or settings['judge_model'] != MODEL:
        raise RuntimeError('Model or turn mismatch with original run.')
    if settings['judge_dev_pairs'] != 50 or settings['judge_val_pairs'] != 50:
        raise RuntimeError('This script is only for the original 20-proposal run.')
    expected_data_hash = manifest.get('problem_provenance', {}).get('test')
    actual_data_hash = sha_file(TEST_DATA)
    if not expected_data_hash or expected_data_hash != actual_data_hash:
        raise RuntimeError('Test dataset checksum does not match original run manifest.')
    baseline_prompt = BASE_PROMPT.read_text(encoding='utf-8').strip()
    if hashlib.sha256(baseline_prompt.encode('utf-8')).hexdigest() != ORIGINAL_PROMPT_SHA256:
        raise RuntimeError('Original baseline system prompt has changed.')
    source = inspect.getsource(get_prediction)
    if 'Which assistant response is better overall?' not in source:
        raise RuntimeError('Current judge does not use the frozen neutral template.')
    for pattern in [r'temperature\s*=\s*0\b', r'max_tokens\s*=\s*16\b', r'stop\s*=\s*\[']:
        if not re.search(pattern, source):
            raise RuntimeError('Judge generation settings differ from frozen setup: ' + pattern)
    if sha_file(SELECTED_CODE) != selection['code_sha256']:
        raise RuntimeError('Selected policy bytes do not match the recorded selection SHA256.')
    original_seed_code = Path('runs') / f'seed-{RUN_ID}' / 'initial_policy.py'
    if not original_seed_code.is_file():
        raise FileNotFoundError(original_seed_code)
    if extract_single_literal_instruction(original_seed_code.read_text(encoding='utf-8')) != baseline_prompt:
        raise RuntimeError('The initial seed was not the unchanged baseline prompt.')
    evolved_prompt = extract_single_literal_instruction(SELECTED_CODE.read_text(encoding='utf-8'))
    if not evolved_prompt or evolved_prompt == baseline_prompt:
        raise RuntimeError('Selected instructions missing or identical to the baseline.')

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if REPORT.exists() or STARTED.exists():
        raise FileExistsError(
            f'Final test has already been started or completed ({STARTED} / {REPORT}). '
            'Do not rerun blindly; inspect prior results.'
        )
    # Lock to prevent a second submission; retain even if this job fails midway.
    with STARTED.open('x', encoding='utf-8') as f:
        f.write(json.dumps({
            'run_id': RUN_ID, 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
            'selected_code_sha256': sha_file(SELECTED_CODE),
            'original_prompt_sha256': ORIGINAL_PROMPT_SHA256,
            'test_data_sha256': actual_data_hash,
        }, indent=2) + '\n')

    records = read_records(TEST_DATA, turn=1)  # ALL eligible first-turn test comparisons
    print(f'Frozen primary run: {RUN_ID}', flush=True)
    print(f'Test dataset hash verified: {actual_data_hash}', flush=True)
    print(f'Eligible first-turn held-out test comparisons: {len(records)}', flush=True)
    print('Original prompt and neutral interface verified; starting one-time paired test.', flush=True)
    client = OpenAI(base_url=MODEL_BASE_URL, api_key='EMPTY', timeout=180, max_retries=0)
    base = evaluate_prompt(client, MODEL, baseline_prompt, records)
    evolved = evaluate_prompt(client, MODEL, evolved_prompt, records)

    br, er = base['rows'], evolved['rows']
    if len(br) != len(records) or len(er) != len(records):
        raise RuntimeError('Evaluator returned an unexpected number of predictions.')
    for idx, (b, e, rec) in enumerate(zip(br, er, records)):
        if (b['question_id'] != e['question_id'] or b['human'] != e['human'] or
                str(b['question_id']) != str(rec['question_id'])):
            raise RuntimeError(f'Paired row mismatch at index {idx}.')
    n = len(records)
    bcorrect = [int(x['correct']) for x in br]
    ecorrect = [int(x['correct']) for x in er]
    both_correct = sum(b and e for b, e in zip(bcorrect, ecorrect))
    base_only = sum(b and not e for b, e in zip(bcorrect, ecorrect))
    evolved_only = sum(e and not b for b, e in zip(bcorrect, ecorrect))
    both_wrong = n - both_correct - base_only - evolved_only
    base_accuracy = sum(bcorrect) / n
    evolved_accuracy = sum(ecorrect) / n
    difference = evolved_accuracy - base_accuracy
    ci = bootstrap_paired_ci(bcorrect, ecorrect)
    p_value = exact_mcnemar_pvalue(base_only, evolved_only)

    report = {
        'protocol': 'One-time primary held-out paired test: original vs 20-proposal selected prompt',
        'run': str(RUN), 'split': 'test', 'turn': 1,
        'model': MODEL, 'baseline_prompt_sha256': ORIGINAL_PROMPT_SHA256,
        'selected_policy_sha256': sha_file(SELECTED_CODE),
        'test_data_sha256': actual_data_hash,
        'n': n, 'baseline_accuracy': base_accuracy,
        'evolved_accuracy': evolved_accuracy,
        'evolved_minus_baseline': difference,
        'bootstrap_95pct_paired_ci': ci,
        'exact_mcnemar_two_sided_p': p_value,
        'both_correct': both_correct,
        'baseline_only_correct': base_only,
        'evolved_only_correct': evolved_only,
        'both_wrong': both_wrong,
        'baseline_labels': dict(Counter(r['prediction'] for r in br)),
        'evolved_labels': dict(Counter(r['prediction'] for r in er)),
        'paired_rows': [
            {'index': i, 'question_id': b['question_id'], 'human': b['human'],
             'baseline_prediction': b['prediction'], 'evolved_prediction': e['prediction'],
             'baseline_correct': b['correct'], 'evolved_correct': e['correct']}
            for i, (b, e) in enumerate(zip(br, er))
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('\n========== FINAL PAIRED HELD-OUT TEST ==========', flush=True)
    print(f'Original baseline: {sum(bcorrect)}/{n} = {base_accuracy:.2%}', flush=True)
    print(f'OpenEvolve selected: {sum(ecorrect)}/{n} = {evolved_accuracy:.2%}', flush=True)
    print(f'Evolved - baseline: {difference:+.2%}', flush=True)
    print(f'95% paired bootstrap CI: [{ci[0]:+.2%}, {ci[1]:+.2%}]', flush=True)
    print(f'Exact two-sided McNemar p-value: {p_value:.4g}', flush=True)
    print(f'Both correct: {both_correct}; baseline only: {base_only}; '
          f'evolved only: {evolved_only}; both wrong: {both_wrong}', flush=True)
    print(f'Saved: {REPORT}', flush=True)
    print('Test was evaluated once with both frozen prompts. Do not retune on test.', flush=True)


if __name__ == '__main__':
    main()
