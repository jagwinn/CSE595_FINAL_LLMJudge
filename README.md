
# Evolving LLM-as-a-Judge Instructions with OpenEvolve

CSE 595: Natural Language Processing  
University of Michigan, Fall 2026

## Project Overview

This project investigates whether LLM-guided evolutionary
optimization can improve the agreement between an LLM
judge and human preference judgments.

We use OpenEvolve to optimize the system instructions
provided to a fixed Qwen2.5-7B-Instruct model. The model
evaluates pairs of assistant responses and predicts one
of three labels: A, B, or TIE.

The goal is to determine whether evolved judging
instructions outperform the original instructions on
held-out MT-Bench human preference comparisons.

## Methodology

- **Framework:** OpenEvolve
- **Model:** Qwen2.5-7B-Instruct, hosted locally using Ollama
- **Dataset:** Processed MT-Bench human preference comparisons
- **Optimization target:** System instructions for an LLM judge
- **Evaluation metric:** Agreement with human preference labels
- **Primary search:** 20 proposal steps
- **Selection:** Validation agreement
- **Final evaluation:** 198 held-out comparisons

Candidate programs define a `judge_instruction()` function
that returns the system instructions. OpenEvolve proposes
revisions to these instructions without modifying the
underlying model weights.

## Results

| Dataset | Original Prompt | Evolved Prompt |
|---|---:|---:|
| Validation (50 comparisons) | 62.00% | 64.00% |
| Held-out Test (198 comparisons) | 63.13% | 62.12% |

The evolved instructions improved validation agreement
by 2 percentage points but did not improve performance
on the held-out test set.

The held-out difference was -1.01 percentage points,
with a 95% paired bootstrap confidence interval of
[-7.58, +5.56] percentage points. An exact McNemar
test gave p = 0.8804.

These results do not provide statistically significant
evidence of improvement from the selected instructions.

## Key Implementation Files

- `prepare_data.py`: Prepare preference-comparison data.
- `judge_prompt.txt`: Original judge instructions.
- `judge_baseline.py`: Evaluate the baseline judge.
- `evaluate_primary_heldout_test.py`: Conduct the final
  held-out comparison.
- `llm_judge/`: Task-specific judge implementation.
- `evolve_harness/`: Shared evolutionary search harness.

## Main Findings

1. OpenEvolve successfully generated and evaluated
   revisions to the judge's system instructions.
2. The selected instructions differed only slightly
   from the original prompt.
3. Improvements observed during search and validation
   did not generalize to held-out comparisons.
4. Held-out evaluation is essential when assessing
   evolutionary prompt optimization.

(* ## Framework Attribution

This project builds on the open-source
[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)
framework. The LLM-as-a-Judge task adaptation,
experimental setup, and analysis were developed
for the CSE 595 final project.

 *)

## Original OpenEvolve Documentation

This project builds on the open-source OpenEvolve framework.

- [Original OpenEvolve repository](https://github.com/algorithmicsuperintelligence/openevolve)
- [Preserved OpenEvolve README](docs/ORIGINAL_OPENEVOLVE_README.md)

The LLM-as-a-Judge task adaptation, evaluation pipeline,
experiments, and analysis were developed for the
University of Michigan CSE 595 final project.
