#!/bin/bash
#SBATCH --job-name=judge-evolve
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=logs/evolve-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
# Defensive: never allow inherited external paid-provider credentials.
unset OPENAI_API_KEY OPENROUTER_API_KEY OR_KEY OPENAI_PERSONAL_KEY || true
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${SCRATCH:-$HOME}/huggingface_cache"
export HF_HUB_OFFLINE=1
mkdir -p "$HF_HOME" logs runs

# Local inference for both the evolutionary generator and the fixed judge.
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.85 \
  > "logs/vllm-${SLURM_JOB_ID}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
ready=0
for _ in $(seq 1 120); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=1; break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then echo 'vLLM exited; check logs' >&2; exit 1; fi
  sleep 3
done
if [ "$ready" -ne 1 ]; then echo 'vLLM not ready' >&2; exit 1; fi

# First run only after validating the setup and baseline separately.
python -m evolve_harness \
  --problem llm_judge.problem:PROBLEM \
  --llm-config local_vllm.yaml \
  --output "runs/judge-${SLURM_JOB_ID}" \
  --iterations 5 --validation-seed-interval 5 --rescore-on none \
  --num-islands 1 --population-size 8 \
  --max-elites-per-island 2 --retain 2 \
  --final-repetitions 1 --parallel-proposals 1 \
  --judge-data-dir data --judge-turn 1 \
  --judge-dev-pairs 10 --judge-val-pairs 20 \
  --run
