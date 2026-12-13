#!/bin/bash
#SBATCH --job-name=cse595-judge
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/judge-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
# Defensive: never allow inherited external paid-provider credentials.
unset OPENAI_API_KEY OPENROUTER_API_KEY OR_KEY OPENAI_PERSONAL_KEY || true
export HF_HOME="${SCRATCH:-$HOME}/huggingface_cache"
export HF_HUB_OFFLINE=1
mkdir -p "$HF_HOME" logs

# Local server and evaluator execute on this SAME allocated compute node.
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.85 \
  > "logs/vllm-${SLURM_JOB_ID}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT

ready=0
for _ in $(seq 1 120); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo 'vLLM stopped early. Inspect logs/vllm-*.log' >&2
    exit 1
  fi
  sleep 3
done
if [ "$ready" -ne 1 ]; then
  echo 'vLLM was not ready before timeout. Inspect the server log.' >&2
  exit 1
fi
python judge_baseline.py --split dev --max-pairs 8 --turn 1 \
  --output "results/baseline_dev_${SLURM_JOB_ID}.json"
