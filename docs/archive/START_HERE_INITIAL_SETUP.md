# CSE 595 OpenEvolve / LLM-as-a-Judge — Start Here



> **Archived setup documentation**
>
> This document describes the initial project setup
> and exploratory implementation. Some configurations
> and instructions are outdated.
>
> For the completed experiment, methodology, and final
> results, see the [main README](../../README.md).


**This folder is the single project root to copy to Great Lakes.** It combines the teammate's `evolve_private-main` fork (`openevolve/`, `evolve_harness/`, and original examples/tests) with our MT-Bench judging experiment and local-GPU job scripts.

**Status:** Assembled and Python-syntax checked; 4 offline unit tests pass. **Not** end-to-end tested on Great Lakes or against a live vLLM server. **Do not submit the GPU jobs before reviewing the code, verifying the instructor permits course-account use, and testing `bwrap` on an allocated compute node.**

## 1. Folder map (the pieces we'll study)

| File / folder | Role | Original or adapted? |
| --- | --- | --- |
| `evolve_harness/` | Teammate's custom evolutionary search, memory, sandbox, checkpointing, search CLI | From teammate; `llm/config.py` has an applied localhost-only change |
| `openevolve/` | Underlying OpenEvolve fork | From teammate |
| `llm_judge/problem.py` | Adapter between MT-Bench task and harness `Problem` API; candidate evaluation and fitness | New |
| `llm_judge/worker.py` | Extracts instructions from an evolved Python candidate **inside the sandbox** | New |
| `llm_judge/judge_utils.py` | Trusted judge calls, response-order swapping, metrics | Adapted from starter |
| `prepare_data.py` | Retrieves MT-Bench human labels, combines repeated votes, creates question-disjoint splits | From starter |
| `judge_prompt.txt` | Frozen, hand-written baseline judge prompt | From starter |
| `judge_baseline.py` | Runs frozen baseline on dev/val/test using the **same evaluator as the harness** | Adapted from starter |
| `example_candidate.py` | Example evolved Python program returning a judge instruction | New |
| `local_vllm.yaml` | **Localhost-only** Qwen configuration for evolution | New |
| `local_patch/local_vllm.patch` | Historical patch applied to the teammate fork; retained for review/traceability | New, **already applied** |
| `baseline.sbatch` | Slurm job to run an 8-pair baseline pilot | Adapted from starter |
| `run_harness.sbatch` | Slurm job to run a 5-iteration evolutionary pilot | New |
| `final_assessment.sbatch` | Deliberately guarded one-time frozen-winner assessment and test baseline | New |
| `tests/llm_judge/` | Small CPU-only fake-model unit tests | New |
| `scripts/llm_judge/inspect_data.py` | Dataset summary without starting a model | New |
| `requirements_project.txt`, `pyproject.toml` | Additional project dependencies / original fork dependencies | New / original |
| `README.md`, `HARNESS.md`, `evolve_harness/README.md` | Teammate's documentation | Original; reference material, not project startup instructions |

The `data/`, `logs/`, `runs/`, and `results/` folders contain placeholder READMEs. Their actual contents will be created later; **the ZIP does not contain MT-Bench data, Qwen weights, a Python environment, or experiment results**.

## 2. Intended sequence

1. **Review code locally with your team:** start with `prepare_data.py`, `llm_judge/judge_utils.py`, `judge_baseline.py`, `llm_judge/worker.py`, `llm_judge/problem.py`, `local_vllm.yaml`, and the Slurm scripts. Understand the fork's `Problem` and sandbox API before evolving anything.
2. **Prepare the Python environment on Great Lakes:** use a supported Python 3.11 or 3.12 version; create a venv named `.venv`; install this bundled project and its extra requirements. Install a cluster-compatible version of vLLM only after checking the Python/CUDA/PyTorch versions.
3. **Cache model and prepare data:** download the Qwen weights to `HF_HOME` and run `python prepare_data.py` (these operations require internet access; do them on a permitted network-enabled host, rather than assuming compute nodes have outbound access).
4. **Inspect the data:** `python scripts/llm_judge/inspect_data.py`. Confirm dev/val/test contain disjoint question IDs and the judge-eligible first-turn subset is nonempty.
5. **Preflight:** run `python -m pytest -q tests/llm_judge` (install pytest if necessary). Check `command -v bwrap` on a compute node and that unprivileged sandbox execution is allowed; if not, stop rather than running untrusted generated Python without isolation.
6. **Baseline pilot:** after approval to spend course resources, submit `sbatch baseline.sbatch`. This uses one GPU and scores eight development comparisons in both orders.
7. **Evolution pilot:** submit `sbatch run_harness.sbatch`. This uses the local model for *both* prompt generation and judging. Review results and logs; this is a pilot, not a research-quality final run.
8. **Scale and analyze:** revise sample sizes/search settings only after observing throughput and confirming the evaluator works. Use validation for selecting a prompt and keep test unseen.
9. **Final assessment:** freeze model/prompt/selection, then submit the guarded `final_assessment.sbatch` job *once* for the selected run. Do not tune or rerun selection after seeing held-out test results.

## 3. Typical commands on Great Lakes (do not submit until reviewed)

Upload the project directory as a single ZIP or copy the folder directly. From a shell, the simplest procedure after upload is:

```bash
unzip cse595_llm_judge_greatlakes.zip
cd cse595_llm_judge_complete
# Select a supported cluster Python 3.11/3.12 environment first.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install -r requirements_project.txt
python -m pip install pytest
# Install compatible vllm separately after checking Great Lakes CUDA/PyTorch.
```

Fetch model weights *before* starting Slurm jobs because those jobs set `HF_HUB_OFFLINE=1`:

```bash
export HF_HOME="${SCRATCH:-$HOME}/huggingface_cache"
# With huggingface_hub installed and appropriate outbound access:
hf download Qwen/Qwen2.5-7B-Instruct
python prepare_data.py
python scripts/llm_judge/inspect_data.py
python -m pytest -q tests/llm_judge
```

After cluster preflight and approval:

```bash
mkdir -p logs runs results
sbatch baseline.sbatch
# Only after a successful baseline:
sbatch run_harness.sbatch
```

**These jobs target `cse595f26_class`/`spgpu` and are based on prior course-account output.** They request one A40 GPU; confirm the account is still valid, the GPU allocation is available, and using it for the final project is permitted. One shared GPU and a 4-hour class-job cap may require smaller runs and checkpoint/resume.

## 4. Evaluation protocol

- **Optimization variable:** a candidate Python module whose `judge_instruction()` returns an evaluation prompt.
- **Fixed judge:** locally hosted `Qwen/Qwen2.5-7B-Instruct`, no model training.
- **Human target:** existing MT-Bench pairwise preference labels (including ties); repeated votes are consolidated and split by question, not by annotation.
- **Primary fitness:** human-preference agreement averaged over original and swapped A/B presentation.
- **Diagnostics:** position consistency, tie rate, invalid-output rate, prompt length, candidate evaluations, and (after verifying instrumentation) token/GPU use.
- **Model selection:** evolution uses dev; the harness uses val for final selection. The held-out test is accessed only after freezing the winner.
- **Baseline:** run `judge_baseline.py` with the same filtered examples and model, preserve separate result files for each run.

## 5. Known limitations / checks before research runs

- **Local provider path is an integration patch:** `evolve_harness/llm/config.py` has already been patched for `http://127.0.0.1:8000/v1`; **do not apply `local_patch/local_vllm.patch` a second time**. Only the provided `local_vllm.yaml` and localhost Slurm scripts should be used to avoid paid provider routes.
- **Great Lakes runtime unverified:** `bwrap` availability/permission, Hugging Face access, vLLM compatibility, installed packages, and end-to-end harness semantics must still be checked on the cluster.
- **Small data:** 3,355 annotations correspond to only 80 original questions; consolidate repeated annotations, restrict to eligible first-turn comparisons initially, and report uncertainty/generalization limits.
- **Human voting:** data preparation picks a unique plurality label (if one exists), not necessarily a strict majority; `vote_counts` are preserved. Decide and document whether to keep plurality examples or require a stricter consensus for final experiments.
- **No leaking test labels:** never use `test.jsonl` to change prompts, hyperparameters, or evaluation procedures.
- **Token budgets:** the modified harness's old paid-provider usage accounting is not guaranteed to cover local Qwen calls. Verify actual token accounting if comparing memory/context optimization efficiency.
- **Candidate safety:** do **not** remove or bypass the bubblewrap requirement merely to get the experiment to run.

## 6. File-by-file walkthrough order

We'll go through each of these in a separate discussion before uploading:

`prepare_data.py` → `llm_judge/judge_utils.py` → `judge_baseline.py` + `judge_prompt.txt` → `llm_judge/worker.py` → `example_candidate.py` → `llm_judge/problem.py` → `evolve_harness/problem.py`/`evolve_harness/search.py` → `local_vllm.yaml` + patched `evolve_harness/llm/config.py` → `baseline.sbatch` → `run_harness.sbatch` → `final_assessment.sbatch`.

This order moves from data and evaluation to evolutionary integration and finally the cluster runtime.
