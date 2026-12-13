"""Demonstration of the code the custom harness will generate/mutate."""

def judge_instruction():
    return (
        'You are an impartial evaluator of two AI-generated conversations '
        'answering the same user request. Compare them for factual correctness, '
        'helpfulness, relevance, and clarity. Avoid position and length bias. '
        'Output exactly one label: A, B, or TIE. '
        'Use TIE only if the responses are equally good.'
    )
