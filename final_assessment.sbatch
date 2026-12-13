#!/bin/bash
#SBATCH --job-name=judge-final-test
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/judge-final-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

# Deliberate, explicit opt-in to ONE final test evaluation after freezing all choices.
if [[ "${CONFIRM_FINAL_ASSESS:-}" != "YES" ]]; then
  echo 'Refusing to assess test data. Submit with --export=ALL,CONFIRM_FINAL_ASSESS=YES,RUN_DIR=runs/YOUR_SELECTED_RUN after freezing model/selection.' >&2
  exit 1
fi
if [[ -z "${RUN_DIR:-}" || ! -f "$RUN_DIR/selection.json" ]]; then
  echo 'Set RUN_DIR to an existing finished run containing selection.json.' >&2
  exit 1
fi
if [[ -e "$RUN_DIR/outer_assessment_started.json" ]]; then
  echo 'Held-out assessment already started for this run. Do not rerun or tune on test results.' >&2
  exit 1
fi
source .venv/bin/activate
unset OPENAI_API_KEY OPENROUTER_API_KEY OR_KEY OPENAI_PERSONAL_KEY || true
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${SCRATCH:-$HOME}/huggingface_cache"
export HF_HUB_OFFLINE=1
mkdir -p "$HF_HOME" logs results

vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 8000 --max-model-len 8192 \
  --gpu-memory-utilization 0.85 > "logs/vllm-final-${SLURM_JOB_ID}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
ready=0
for _ in $(seq 1 120); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=1; break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then echo 'vLLM exited; inspect its log' >&2; exit 1; fi
  sleep 3
done
if [[ "$ready" -ne 1 ]]; then echo 'vLLM did not become ready' >&2; exit 1; fi

# Baseline is scored on the same held-out test split without mutating the evolved prompt.
python judge_baseline.py --split test --max-pairs 0 --turn 1 \
  --output "results/baseline_test_${SLURM_JOB_ID}.json"

# Harness verifies frozen selection/provenance and refuses repeated assessments.
python -m evolve_harness --problem llm_judge.problem:PROBLEM \
  --output "$RUN_DIR" --assess
