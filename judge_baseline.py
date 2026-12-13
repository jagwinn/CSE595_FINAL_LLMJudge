# """Run the fixed-prompt baseline on any approved MT-Bench split.

# IMPORTANT: test data should be evaluated once, after model/prompt selection.
# """
# import argparse
# import json
# import hashlib
# from pathlib import Path
# from openai import OpenAI

# from llm_judge.problem import read_records, MODEL_BASE_URL
# from llm_judge.judge_utils import evaluate_prompt


# def main():
#     p = argparse.ArgumentParser()
#     p.add_argument('--split', choices=('dev','val','test'), default='dev')
#     p.add_argument('--turn', type=int, choices=(1,2), default=1)
#     p.add_argument('--max-pairs', type=int, default=8, help='0 means all eligible pairs')
#     p.add_argument('--prompt', default='judge_prompt.txt')
#     p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
#     p.add_argument('--output', default=None, help='Optional unique JSON report filename')
#     args = p.parse_args()
    
#     if args.max_pairs < 0:
#         p.error('--max-pairs must be >= 0')
#     if args.split == 'test':
#         print('FINAL TEST ONLY: do not use this run to tune or select prompts.')
        
#     out = Path(args.output or f'results/baseline_{args.split}_turn{args.turn}.json')
#     if out.exists():
#         raise SystemExit(f'Refusing to overwrite existing result: {out}')        
    
#     instruction = Path(args.prompt).read_text(encoding='utf-8').strip()
#     if not instruction:
#         raise ValueError("Judging prompt is empty")
#     prompt_hash = hashlib.sha256(
#         instruction.encode('utf-8')
#     ).hexdigest()
    
    
#     records = read_records(Path('data') / f'{args.split}.jsonl', args.turn)
#     selected = records[:args.max_pairs] if args.max_pairs else records
    
#     client = OpenAI(base_url=MODEL_BASE_URL, api_key='EMPTY', timeout=180, max_retries=0)
#     report = evaluate_prompt(client, args.model, instruction, selected)
    
#     out.parent.mkdir(parents=True, exist_ok=True)
#     out.write_text(json.dumps({'split':args.split,'model':args.model,'turn':args.turn,
#         'metrics':report['metrics'],'rows':report['rows']}, indent=2)+'\n', encoding='utf-8')
    
#     print(json.dumps(report['metrics'], indent=2))
#     print('Saved:',out)


# if __name__ == '__main__':
#     main()



"""Run the fixed-prompt baseline on an MT-Bench split.

IMPORTANT: Evaluate test data only after prompt selection.
"""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from openai import OpenAI

from llm_judge.problem import (
    read_records,
    MODEL_BASE_URL,
    MAX_CONTEXT_CHARS
)
from llm_judge.judge_utils import evaluate_prompt


def require_local_endpoint(url):
    """Make sure Qwen is running locally."""
    parsed = urlsplit(url)

    if (
        parsed.scheme != 'http'
        or parsed.hostname not in {
            '127.0.0.1', 'localhost', '::1'
        }
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise SystemExit(
            f'Refusing non-local model endpoint: {url}'
        )


def main():
    p = argparse.ArgumentParser()

    p.add_argument('--split', choices=('dev', 'val', 'test'),
                   default='dev')
    p.add_argument('--turn', type=int, choices=(1, 2),
                   default=1)
    p.add_argument('--max-pairs', type=int, default=8,
                   help='0 means all eligible pairs')
    p.add_argument('--prompt', default='judge_prompt.txt')
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--output', default=None)

    args = p.parse_args()

    if args.max_pairs < 0:
        p.error('--max-pairs must be >= 0')

    if args.split == 'test':
        print('FINAL TEST ONLY: do not use this run to select prompts.')

    # Check output before running expensive LLM inference
    out = Path(
        args.output or
        f'results/baseline_{args.split}_turn{args.turn}.json'
    )

    if out.exists():
        raise SystemExit(
            f'Refusing to overwrite existing result: {out}'
        )

    # Ensure we only connect to our local Qwen server
    require_local_endpoint(MODEL_BASE_URL)

    # Load the original judging prompt
    prompt_path = Path(args.prompt)
    instruction = prompt_path.read_text(
        encoding='utf-8'
    ).strip()

    if not instruction:
        raise ValueError('Judging prompt is empty')

    prompt_hash = hashlib.sha256(
        instruction.encode('utf-8')
    ).hexdigest()

    # Load prepared MT-Bench data
    data_path = Path('data') / f'{args.split}.jsonl'
    records = read_records(data_path, args.turn)

    selected = (
        records[:args.max_pairs]
        if args.max_pairs
        else records
    )

    print(f'Evaluating {len(selected)} comparisons')

    # Connect to Qwen through local vLLM
    client = OpenAI(
        base_url=MODEL_BASE_URL,
        api_key='EMPTY',
        timeout=180,
        max_retries=0
    )

    # Evaluate original judging prompt
    report = evaluate_prompt(
        client,
        args.model,
        instruction,
        selected
    )

    # Save configuration and results
    result = {
        'configuration': {
            'split': args.split,
            'turn': args.turn,
            'model': args.model,
            'prompt_text': instruction,
            'prompt_sha256': prompt_hash,
            'dataset_file': str(data_path),
            'max_context_chars': MAX_CONTEXT_CHARS,
            'eligible_pairs': len(records),
            'selected_pairs': len(selected)
        },
        'metrics': report['metrics'],
        'rows': report['rows']
    }

    out.parent.mkdir(parents=True, exist_ok=True)

    out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8'
    )

    print(json.dumps(report['metrics'], indent=2))
    print('Saved:', out)


if __name__ == '__main__':
    main()
