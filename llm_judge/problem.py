# """MT-Bench judging prompt optimization using the custom evolve_harness Problem API.

# Data is owned by this trusted module; generated code can only return instructions.
# Candidate evaluation runs the fixed Qwen judge on the compute node through vLLM.
# """
# from __future__ import annotations

# import json
# import random
# from pathlib import Path

# from openai import OpenAI

# from evolve_harness.problem import InvalidCandidate, Problem
# from evolve_harness.records import digest, save_json, sha256
# from evolve_harness.sandbox import SandboxLimits, run_isolated
# from .judge_utils import format_conversation, evaluate_prompt

# HERE = Path(__file__).resolve().parent
# WORKER = HERE / 'worker.py'
# MODEL_BASE_URL = 'http://127.0.0.1:8000/v1'  # Local only, no external inference.
# LIMITS = SandboxLimits(cpu_seconds=5, wall_seconds=20, address_bytes=512 * 1024**2)
# MAX_INSTRUCTION_CHARS = 1600
# MAX_CONTEXT_CHARS = 14000  # Pilot: avoid examples that might exceed the model context.


# def check_output(payload):
#     if not isinstance(payload, dict):
#         raise InvalidCandidate('Worker returned no dictionary', stage='output_validation')
#     prompt = payload.get('instruction')
#     if not isinstance(prompt, str) or not 30 <= len(prompt.strip()) <= MAX_INSTRUCTION_CHARS:
#         raise InvalidCandidate('Prompt must be 30 to 1600 characters long', stage='output_validation')
#     return prompt.strip()


# def read_records(path, turn):
#     records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
#     records = [r for r in records if r['turn'] == turn and
#                (len(format_conversation(r['conversation_a'])) +
#                 len(format_conversation(r['conversation_b']))) <= MAX_CONTEXT_CHARS]
#     if not records:
#         raise ValueError(f'No eligible comparisons in {path} for turn={turn}')
#     return records


# class JudgeEvaluator:
#     def __init__(self, records, model, evidence, *, max_pairs):
#         self.records = records
#         self.model = model
#         self.evidence = Path(evidence)
#         self.max_pairs = max_pairs
#         self.client = OpenAI(base_url=MODEL_BASE_URL, api_key='EMPTY', timeout=180.0,
#                              max_retries=0)

#     def extract(self, code):
#         try:
#             return run_isolated(WORKER, code, {}, limits=LIMITS,
#                                 max_source_bytes=6000, parse=check_output)
#         except InvalidCandidate:
#             raise
#         # Note: sandbox library will report candidate output errors as InvalidCandidate.
#         # Infrastructure errors (including missing bwrap) must abort the run.

#     # def evaluate(self, code, seeds):
#     #     prompt = self.extract(code)
#     #     seed = str(tuple(seeds))
#     #     # Identical seed + dataset -> identical subset across candidate evaluations.
#     #     records = list(self.records)
#     #     random.Random(seed).shuffle(records)
#     #     selected = records[:self.max_pairs] if self.max_pairs > 0 else records
#     #     report = evaluate_prompt(self.client, self.model, prompt, selected)
#     #     rows = report['rows']
#     #     metrics = report['metrics']
#     #     n = metrics['pairs']
#     #     agreement = metrics['human_agreement']
#     #     consistency = metrics['position_consistency']
#     #     tie_rate = metrics['tie_rate']
#     #     invalid_rate = metrics['invalid_rate']
#     #     combined_score = max(1e-6, agreement)
#     #     key = digest(json.dumps({'source': digest(code), 'seed': seed,
#     #                              'n': n, 'sample': [r['question_id'] for r in rows]}))
#     #     save_json(self.evidence / key / 'result.json', {
#     #         'human_agreement': agreement,
#     #         'position_consistency': consistency,
#     #         'tie_rate': tie_rate,
#     #         'invalid_rate': invalid_rate,
#     #         'pairs': n,
#     #         'rows': rows,
#     #     })
#     #     return ({'combined_score': combined_score,
#     #              'prompt_length': float(len(prompt))}, {'evaluation': key})
    

#     def evaluate(self, code, seeds):
#         prompt = self.extract(code)

#         seed = str(tuple(seeds))
#         records = list(self.records)
#         random.Random(seed).shuffle(records)

#         selected = (
#             records[:self.max_pairs]
#             if self.max_pairs > 0
#             else records
#         )

#         report = evaluate_prompt(
#             self.client,
#             self.model,
#             prompt,
#             selected
#         )

#         agreement = report['metrics']['human_agreement']
#         count = report['metrics']['pairs']

#         key = digest(json.dumps({
#             'source': digest(code),
#             'seed': seed,
#             'n': count,
#             'sample': [
#                 r['question_id']
#                 for r in report['rows']
#             ]
#         }))

#         save_json(self.evidence / key / 'result.json', {
#             'human_agreement': agreement,
#             'pairs': count,
#             'rows': report['rows']
#         })

#         return (
#             {
#                 'combined_score': max(1e-6, agreement),
#                 'prompt_length': float(len(prompt))
#             },
#             {'evaluation': key}
#         )



# class JudgeProblem(Problem):
#     name = 'llm_judge'
#     entrypoint = 'judge_instruction()'
#     candidate_noun = 'judging-instruction program'
#     max_source_bytes = 6000
#     archive_dimensions = {'prompt_length': 8}
#     reference_score = None  # Baselines run separately; no invented numeric reference.
#     reference_label = 'baseline_judge'
#     evaluation_timeout = 1800

#     def add_arguments(self, parser):
#         parser.add_argument('--judge-data-dir', default='data')
#         parser.add_argument('--judge-model', default='Qwen/Qwen2.5-7B-Instruct')
#         parser.add_argument('--judge-turn', type=int, default=1, choices=(1, 2))
#         parser.add_argument('--judge-dev-pairs', type=int, default=10)
#         parser.add_argument('--judge-val-pairs', type=int, default=20)
#         parser.add_argument('--judge-test-pairs', type=int, default=0)

#     def check_settings(self, settings):
#         for key in ('judge_dev_pairs', 'judge_val_pairs'):
#             if settings[key] < 1:
#                 raise ValueError(f'{key} must be positive')
#         if settings['judge_test_pairs'] < 0:
#             raise ValueError('judge_test_pairs cannot be negative')
#         for phase in ('dev', 'val', 'test'):
#             if not (Path(settings['judge_data_dir']) / f'{phase}.jsonl').is_file():
#                 raise ValueError(f'Missing {phase}.jsonl in {settings["judge_data_dir"]}')

#     def describe(self, settings, seeds):
#         return {'task': 'pairwise preference judging', 'model': settings['judge_model'],
#                 'turn': settings['judge_turn'], 'development_subset': settings['judge_dev_pairs'],
#                 'selection_subset': settings['judge_val_pairs'],
#                 'final_test': 'one-time only via --assess'}

#     def provenance(self, settings):
#         folder = Path(settings['judge_data_dir'])
#         return {name: sha256(folder / f'{name}.jsonl') for name in ('dev', 'val', 'test')}

#     # def system_message(self, currency):
#     #     return ("Improve an LLM's pairwise judging instructions. Produce a complete, "
#     #             "valid Python module with def judge_instruction(): returning a single "
#     #             "instruction string of 30 to 1600 characters. The instructions must "
#     #             "tell the fixed judge to compare two assistants' conversations and "
#     #             "respond with exactly A, B, or TIE. Don't access data, use the "
#     #             "network, or change any evaluator code. Never embed specific "
#     #             "answers or training examples from the dataset in the candidate. "
#     #             "The fitness score is accuracy against human preference labels "
#     #             "averaged across both response orders. You may change only the "
#     #             "judging instruction string. " + currency)
    
    
#     def system_message(self, currency):
#         return (
#             "Improve an LLM's pairwise judging instructions. "
#             "Produce a complete Python module with "
#             "def judge_instruction(): returning one instruction "
#             "string of 30 to 1600 characters. "
#             "The instructions must tell the fixed judge to "
#             "compare two conversations and output exactly "
#             "A, B, or TIE. "
#             "Do not access data, use the network, or change "
#             "evaluator code. "
#             "Never include specific dataset answers in the "
#             "candidate. "
#             "Fitness is agreement with human preferences "
#             "in the original response order. "
#             "Change only the judging instruction string. "
#             + currency
#         )

#     def make_evaluator(self, settings, evidence, *, attempts=None):
#         return self._evaluator(settings, evidence, 'dev', settings['judge_dev_pairs'])

#     def make_final_evaluator(self, settings, evidence):
#         return self._evaluator(settings, evidence, 'val', settings['judge_val_pairs'])

#     def _evaluator(self, settings, evidence, split, max_pairs):
#         records = read_records(Path(settings['judge_data_dir']) / f'{split}.jsonl',
#                                settings['judge_turn'])
#         return JudgeEvaluator(records, settings['judge_model'], Path(evidence) / split,
#                               max_pairs=max_pairs)

#     def assess(self, output, manifest, code):
#         if code is None:
#             raise ValueError('Selected candidate code is missing')
#         settings = manifest['problem_settings']
#         evaluator = self._evaluator(settings, Path(output) / 'outer_evidence', 'test',
#                                     settings['judge_test_pairs'])
#         metrics, details = evaluator.evaluate(code, ('final_test',))
#         return {**metrics, **details, 'phase': 'test'}


# PROBLEM = JudgeProblem()

"""MT-Bench judging prompt optimization using the custom evolve_harness Problem API.

Data is owned by this trusted module; generated code can only return instructions.
Candidate evaluation runs the fixed Qwen judge on the compute node through vLLM.
"""
from __future__ import annotations

import json
import ast
import random
from pathlib import Path

from openai import OpenAI

from evolve_harness.problem import InvalidCandidate, Problem
from evolve_harness.records import digest, save_json, sha256
from evolve_harness.sandbox import SandboxLimits, run_isolated
from .judge_utils import format_conversation, evaluate_prompt

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'worker.py'
MODEL_BASE_URL = 'http://127.0.0.1:8000/v1'  # Local only, no external inference.
LIMITS = SandboxLimits(cpu_seconds=5, wall_seconds=20, address_bytes=512 * 1024**2)
MAX_INSTRUCTION_CHARS = 1600
MAX_CONTEXT_CHARS = 14000  # Pilot: avoid examples that might exceed the model context.


def check_output(payload):
    if not isinstance(payload, dict):
        raise InvalidCandidate('Worker returned no dictionary', stage='output_validation')
    prompt = payload.get('instruction')
    if not isinstance(prompt, str) or not 30 <= len(prompt.strip()) <= MAX_INSTRUCTION_CHARS:
        raise InvalidCandidate('Prompt must be 30 to 1600 characters long', stage='output_validation')
    return prompt.strip()


def read_records(path, turn):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    records = [r for r in records if r['turn'] == turn and
               (len(format_conversation(r['conversation_a'])) +
                len(format_conversation(r['conversation_b']))) <= MAX_CONTEXT_CHARS]
    if not records:
        raise ValueError(f'No eligible comparisons in {path} for turn={turn}')
    return records


class JudgeEvaluator:
    def __init__(self, records, model, evidence, *, max_pairs):
        self.records = records
        self.model = model
        self.evidence = Path(evidence)
        self.max_pairs = max_pairs
        self.client = OpenAI(base_url=MODEL_BASE_URL, api_key='EMPTY', timeout=180.0,
                             max_retries=0)

    # def extract(self, code):
    #     try:
    #         return run_isolated(WORKER, code, {}, limits=LIMITS,
    #                             max_source_bytes=6000, parse=check_output)
    #     except InvalidCandidate:
    #         raise
    #     # Note: sandbox library will report candidate output errors as InvalidCandidate.
    #     # Infrastructure errors (including missing bwrap) must abort the run.
    
    def extract(self, code):
        # Reject oversized candidates
        if not isinstance(code, str) or len(code.encode('utf-8')) > 6000:
            raise InvalidCandidate(
                'Candidate source exceeds limit',
                stage='input_validation'
            )

        # Parse Python syntax without executing it
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            raise InvalidCandidate(
                'Invalid Python syntax',
                stage='input_validation'
            ) from None

        # Require exactly one function
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise InvalidCandidate(
                'Expected only judge_instruction()',
                stage='input_validation'
            )

        fn = tree.body[0]

        # No decorators, parameters, or additional statements
        if (
            fn.name != 'judge_instruction'
            or fn.decorator_list
            or fn.args.posonlyargs
            or fn.args.args
            or fn.args.kwonlyargs
            or fn.args.vararg
            or fn.args.kwarg
            or fn.args.defaults
            or any(x is not None for x in fn.args.kw_defaults)
            or len(fn.body) != 1
        ):
            raise InvalidCandidate(
                'judge_instruction() must contain one return',
                stage='input_validation'
            )

        # Accept only a literal string, never executable expressions
        ret = fn.body[0]

        if (
            not isinstance(ret, ast.Return)
            or not isinstance(ret.value, ast.Constant)
            or not isinstance(ret.value.value, str)
        ):
            raise InvalidCandidate(
                'Return a literal string',
                stage='input_validation'
            )

        return check_output({'instruction': ret.value.value})


    def evaluate(self, code, seeds):
        prompt = self.extract(code)
        seed = str(tuple(seeds))
        records = list(self.records)
        random.Random(seed).shuffle(records)
        selected = records[:self.max_pairs] if self.max_pairs > 0 else records

        report = evaluate_prompt(self.client, self.model, prompt, selected)
        agreement = report['metrics']['human_agreement']
        count = report['metrics']['pairs']

        key = digest(json.dumps({
            'source': digest(code),
            'seed': seed,
            'n': count,
            'sample': [r['question_id'] for r in report['rows']],
        }))
        save_json(self.evidence / key / 'result.json', {
            'human_agreement': agreement,
            'pairs': count,
            'rows': report['rows'],
        })

        # The harness requires combined_score > 0, even if accuracy is zero.
        return (
            {
                'combined_score': max(1e-6, agreement),
                'prompt_length': float(len(prompt)),
            },
            {'evaluation': key},
        )



class JudgeProblem(Problem):
    name = 'llm_judge'
    entrypoint = 'judge_instruction()'
    candidate_noun = 'judging-instruction program'
    max_source_bytes = 6000
    archive_dimensions = {'prompt_length': 8}
    reference_score = None  # Baselines run separately; no invented numeric reference.
    reference_label = 'baseline_judge'
    evaluation_timeout = 1800

    def add_arguments(self, parser):
        parser.add_argument('--judge-data-dir', default='data')
        parser.add_argument('--judge-model', default='Qwen/Qwen2.5-7B-Instruct')
        parser.add_argument('--judge-turn', type=int, default=1, choices=(1, 2))
        parser.add_argument('--judge-dev-pairs', type=int, default=10)
        parser.add_argument('--judge-val-pairs', type=int, default=20)
        parser.add_argument('--judge-test-pairs', type=int, default=0)

    def check_settings(self, settings):
        for key in ('judge_dev_pairs', 'judge_val_pairs'):
            if settings[key] < 1:
                raise ValueError(f'{key} must be positive')
        if settings['judge_test_pairs'] < 0:
            raise ValueError('judge_test_pairs cannot be negative')
        for phase in ('dev', 'val', 'test'):
            if not (Path(settings['judge_data_dir']) / f'{phase}.jsonl').is_file():
                raise ValueError(f'Missing {phase}.jsonl in {settings["judge_data_dir"]}')

    def describe(self, settings, seeds):
        return {'task': 'pairwise preference judging', 'model': settings['judge_model'],
                'turn': settings['judge_turn'], 'development_subset': settings['judge_dev_pairs'],
                'selection_subset': settings['judge_val_pairs'],
                'final_test': 'one-time only via --assess'}

    def provenance(self, settings):
        folder = Path(settings['judge_data_dir'])
        return {name: sha256(folder / f'{name}.jsonl') for name in ('dev', 'val', 'test')}

    # def system_message(self, currency):
    #     return (
    #         "Improve an LLM's pairwise judging instructions. Produce a complete "
    #         "Python module with def judge_instruction(): returning one instruction "
    #         "string of 30 to 1600 characters. The instructions must tell the "
    #         "fixed judge to compare two conversations and output exactly A, B, "
    #         "or TIE. Do not access data, use the network, or change evaluator "
    #         "code. Never include specific dataset answers in the candidate. "
    #         "Fitness is agreement with human preferences in the original "
    #         "response order. Change only the judging instruction string. "
    #         + currency
    #     )
    
    # def system_message(self, currency):
    #     return (
    #         "Improve the judging instructions for an LLM that "
    #         "compares two AI assistant conversations. "

    #         "Generate a complete Python module containing exactly "
    #         "one function named judge_instruction(). "
    #         "The function must take no arguments and contain "
    #         "exactly one return statement. "

    #         "That return statement must return a literal string "
    #         "between 30 and 1600 characters long. "
    #         "Do not use variables, f-strings, concatenation, "
    #         "helper functions, imports, or other executable code. "

    #         "The returned instructions must tell the judge to "
    #         "compare the conversations and respond with exactly "
    #         "A, B, or TIE. "

    #         "Your goal is to improve agreement with human "
    #         "preference labels. Fitness is the accuracy of the "
    #         "judge's predictions in the original response order. "

    #         "Only modify the judging instruction text. "
    #         "Do not include specific dataset answers. "
    #         "Output Python code only, without Markdown fences. "

    #         + currency
    #     )
    
    def system_message(self, currency):
        return (
            "Improve the judging instructions of an LLM that "
            "compares two AI assistant conversations. "
            "Our goal is to maximize agreement with human preferences. "

            "The current Python program contains one function, "
            "judge_instruction(), returning a literal string. "
            "Only modify the text of that returned string. "

            "The resulting program must still contain exactly one "
            "function named judge_instruction(), taking no arguments "
            "and returning a literal string of 30 to 1600 characters. "
            "Do not use imports, variables, f-strings, or helper functions. "

            "IMPORTANT: Output SEARCH/REPLACE patches, "
            "not a complete Python program. "
            "Use this exact format:\n"

            "<<<<<<< SEARCH\n"
            "Exact existing code copied from the current program\n"
            "=======\n"
            "Replacement code\n"
            ">>>>>>> REPLACE\n"

            "The SEARCH text must match the current program exactly. "
            "Prefer changing only the return statement. "
            "Do not include Markdown fences or explanations. "
            "Do not include specific dataset answers. "
            "The judge must continue to output A, B, or TIE. "

            + currency
        )



    def make_evaluator(self, settings, evidence, *, attempts=None):
        return self._evaluator(settings, evidence, 'dev', settings['judge_dev_pairs'])

    def make_final_evaluator(self, settings, evidence):
        return self._evaluator(settings, evidence, 'val', settings['judge_val_pairs'])

    def _evaluator(self, settings, evidence, split, max_pairs):
        records = read_records(Path(settings['judge_data_dir']) / f'{split}.jsonl',
                               settings['judge_turn'])
        return JudgeEvaluator(records, settings['judge_model'], Path(evidence) / split,
                              max_pairs=max_pairs)

    def assess(self, output, manifest, code):
        if code is None:
            raise ValueError('Selected candidate code is missing')
        settings = manifest['problem_settings']
        evaluator = self._evaluator(settings, Path(output) / 'outer_evidence', 'test',
                                    settings['judge_test_pairs'])
        metrics, details = evaluator.evaluate(code, ('final_test',))
        return {**metrics, **details, 'phase': 'test'}


PROBLEM = JudgeProblem()

