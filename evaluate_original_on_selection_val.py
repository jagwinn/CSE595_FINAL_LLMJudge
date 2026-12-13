"""Evaluate the unchanged Qwen baseline on the exact validation cases used in
OpenEvolve run 66454087's final selection. Never reads test data.

Run inside cse595_llm_judge_complete with Ollama locally at 127.0.0.1:8000.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import random

from openai import OpenAI
from llm_judge.problem import MODEL_BASE_URL, read_records
from llm_judge.judge_utils import evaluate_prompt, get_prediction

RUN = Path('runs/judge-ollama-66454087')
EXPECTED_PROMPT_SHA256 = 'f184189af861920612cdad0479e94caca6e708740cfc2940680c0b0a396f07e0'
MODEL = 'qwen2.5:7b-instruct'


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_selection_evidence(run: Path, selection: dict):
    """Find the saved validation evaluation corresponding to the chosen finalist."""
    selected_hash = selection['code_sha256']
    matching = [x for x in selection['candidates'] if x['code_sha256'] == selected_hash]
    if len(matching) != 1:
        raise RuntimeError('Cannot uniquely locate chosen finalist in selection.json')
    evaluation_id = matching[0]['evaluation']
    if not evaluation_id:
        raise RuntimeError('Chosen finalist has no saved validation evaluation ID')
    # Original harness uses <run>/evidence/val/<evaluation-id>/result.json.
    candidates = [run / 'evidence' / 'val' / evaluation_id / 'result.json']
    # Handle run layouts using manifest subdirectories / archived snapshots.
    candidates.extend(p for p in run.rglob('result.json') if evaluation_id in p.parts)
    for path in candidates:
        if path.is_file():
            return path, json.loads(path.read_text(encoding='utf-8'))
    raise FileNotFoundError(
        'Could not find the stored 64% finalist validation evidence. '
        f'Expected an evidence/val/{evaluation_id}/result.json below {run}. '
        'Do not substitute the first 50 validation rows; those are a different sample.'
    )


def main():
    assert MODEL_BASE_URL.rstrip('/') == 'http://127.0.0.1:8000/v1', MODEL_BASE_URL
    manifest_file = RUN / 'manifest.json'
    selection_file = RUN / 'selection.json'
    if not manifest_file.is_file() or not selection_file.is_file():
        raise FileNotFoundError(f'Expected both manifest.json and selection.json in {RUN}')
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    selection = json.loads(selection_file.read_text(encoding='utf-8'))
    assert selection['kind'] == 'candidate', 'The selected result is not a candidate'
    assert selection.get('outer_evaluated') is False, 'Test evaluation may already have been run'
    assert selection.get('manifest_sha256') == sha256_file(manifest_file), 'Manifest checksum mismatch'
    settings = manifest['problem_settings']
    assert settings['judge_turn'] == 1, 'Expected turn 1 from the recent run'
    assert settings['judge_model'] == MODEL, f'Model mismatch: {settings["judge_model"]}'
    assert settings['judge_val_pairs'] == 50, 'Expected 50 validation pairs'

    prompt_path = Path('judge_prompt.txt')
    prompt = prompt_path.read_text(encoding='utf-8').strip()
    prompt_sha = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
    assert prompt_sha == EXPECTED_PROMPT_SHA256, 'Original starting prompt has changed!'
    judge_src = inspect.getsource(get_prediction)
    assert 'Which assistant response is better overall?' in judge_src, (
        'This is not the frozen neutral judging template. Aborting rather than using a different interface.'
    )

    data_file = Path(settings.get('judge_data_dir', 'data')) / 'val.jsonl'
    recorded_sha = manifest.get('problem_provenance', {}).get('val')
    current_sha = sha256_file(data_file)
    if recorded_sha is not None and recorded_sha != current_sha:
        raise RuntimeError('Validation dataset differs from the one used by OpenEvolve')
    eligible = read_records(data_file, turn=settings['judge_turn'])
    # This is the final-selection sampling rule in the judge evaluator:
    seeds = tuple(manifest['final_selection_seeds'])
    random_seed = str(seeds)
    ordered = list(eligible)
    random.Random(random_seed).shuffle(ordered)
    sample = ordered[:settings['judge_val_pairs']]

    evidence_path, evidence = load_selection_evidence(RUN, selection)
    saved_rows = evidence['rows']
    if len(saved_rows) != len(sample):
        raise RuntimeError(f'Saved finalist has {len(saved_rows)} rows, expected {len(sample)}')
    for i, (record, saved) in enumerate(zip(sample, saved_rows), start=1):
        if str(record['question_id']) != str(saved['question_id']):
            raise RuntimeError(
                f'Validation sampling mismatch at row {i}: '
                f'{record["question_id"]!r} != {saved["question_id"]!r}'
            )
        if 'human' in saved and record['winner'] != saved['human']:
            raise RuntimeError(f'Human label mismatch at row {i}')

    saved_score = float(evidence.get('human_agreement', selection['combined_score']))
    if abs(saved_score - float(selection['combined_score'])) > 1e-9:
        raise RuntimeError('Selected validation score does not match evidence')

    output = Path('results') / (
        f'baseline_paired_val_66454087_{os.environ.get("SLURM_JOB_ID", "local")}.json'
    )
    if output.exists():
        raise FileExistsError(f'Will not overwrite existing report: {output}')
    print('Original baseline prompt unchanged. SHA256:', prompt_sha, flush=True)
    print('Frozen judging function includes neutral template.', flush=True)
    print(f'Validation dataset SHA256: {current_sha}', flush=True)
    print(f'Final-selection random seeds: {seeds}', flush=True)
    print(f'Verified exact {len(sample)} final-selection validation cases against: {evidence_path}', flush=True)
    print(f'Previously selected evolved candidate: {selection["combined_score"]:.2%}', flush=True)
    print('Evaluating original baseline on these same validation cases (no test data)...', flush=True)

    client = OpenAI(base_url=MODEL_BASE_URL, api_key='EMPTY', timeout=180, max_retries=0)
    report = evaluate_prompt(client, MODEL, prompt, sample)
    baseline_score = float(report['metrics']['human_agreement'])
    improvement = saved_score - baseline_score

    result = {
        'run': str(RUN), 'split': 'val', 'test_accessed': False,
        'model': MODEL, 'original_prompt_sha256': prompt_sha,
        'val_data_sha256': current_sha, 'final_selection_seeds': seeds,
        'sample_question_ids': [r['question_id'] for r in sample],
        'sample_size': len(sample), 'selection_evidence': str(evidence_path),
        'baseline_metrics': report['metrics'], 'baseline_rows': report['rows'],
        'evolved_selected_score_from_original_validation': saved_score,
        'evolved_selected_rows_from_original_validation': saved_rows,
        'evolved_minus_baseline_accuracy': improvement,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('\n==== SAME VALIDATION CASES ====')
    print('Baseline metrics:', json.dumps(report['metrics'], indent=2), flush=True)
    print(f'Original baseline accuracy: {baseline_score:.1%}', flush=True)
    print(f'Evolved selected accuracy: {saved_score:.1%}', flush=True)
    print(f'Evolved - original difference: {improvement:+.1%} (validation only)', flush=True)
    print(f'Saved: {output}', flush=True)
    print('No test data accessed, and no project prompts or evaluator code changed.', flush=True)


if __name__ == '__main__':
    main()
