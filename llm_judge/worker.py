"""Trusted sandbox worker: extract an instruction from untrusted candidate code.

The isolated worker has no access to the MT-Bench labels, model server or network.
It returns only a candidate-controlled prompt string for trusted host evaluation.
"""
import importlib.util
import json


def main():
    with open('/input.json', encoding='utf-8') as handle:
        json.load(handle)  # No private data is passed into this worker.
    spec = importlib.util.spec_from_file_location('candidate', '/candidate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    instruction = module.judge_instruction()
    with open('/output/result.json', 'w', encoding='utf-8') as handle:
        json.dump({'instruction': instruction}, handle)


if __name__ == '__main__':
    main()
