#!/bin/bash
#SBATCH --job-name=judge-evolve-ollama
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=logs/evolve-ollama-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load mamba/py3.11
module load ollama/0.24.0
source .venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OLLAMA_MODELS="$HOME/.ollama/models"
export OLLAMA_HOST="127.0.0.1:8000"
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_CONTEXT_LENGTH=8192
export OLLAMA_NO_CLOUD=1
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
unset OPENAI_API_KEY OPENROUTER_API_KEY OR_KEY OPENAI_PERSONAL_KEY || true
mkdir -p logs runs

# Generated candidate Python code must run inside Bubblewrap isolation.
# if ! command -v bwrap >/dev/null 2>&1; then
#   echo 'Missing bwrap (Bubblewrap sandbox). Evolution cannot safely run.' >&2
#   exit 1
# fi

ollama serve > "logs/ollama-evolve-server-${SLURM_JOB_ID}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT

ready=0
for _ in $(seq 1 45); do
  if python -c 'import http.client; c=http.client.HTTPConnection("127.0.0.1",8000,timeout=3); c.request("GET","/api/tags"); r=c.getresponse(); assert r.status == 200, f"HTTP {r.status}"; c.close()' >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "Ollama stopped unexpectedly; check logs/ollama-evolve-server-${SLURM_JOB_ID}.log" >&2
    exit 1
  fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo 'Ollama did not start on localhost:8000' >&2
  exit 1
fi

echo 'Ollama ready; checking locally installed model:'
ollama list

# Build a REAL evaluated seed from the exact baseline text; no synthetic metrics.
SEED_DIR="runs/seed-${SLURM_JOB_ID}"
RUN_DIR="runs/judge-ollama-${SLURM_JOB_ID}"
python prepare_judge_seed.py \
  --prompt judge_prompt.txt \
  --data data/dev.jsonl \
  --model qwen2.5:7b-instruct \
  --turn 1 --pairs 10 \
  --output "$SEED_DIR"

# The custom harness supports re-scoring a prior initialization as the first parent.
# No new initial prompt is generated; search mutates the fixed baseline.
python -m evolve_harness \
  --problem llm_judge.problem:PROBLEM \
  --llm-config local_ollama.yaml \
  --initial-from "$SEED_DIR" \
  --output "$RUN_DIR" \
  --iterations 60 --validation-seed-interval 5 --rescore-on none \
  --num-islands 1 --population-size 8 \
  --max-elites-per-island 2 --retain 2 \
  --final-repetitions 1 --parallel-proposals 1 \
  --judge-data-dir data --judge-model qwen2.5:7b-instruct \
  --judge-turn 1 --judge-dev-pairs 100 --judge-val-pairs 100 \
  --run

echo "Finished evolution. Seed: $SEED_DIR; Run: $RUN_DIR"
echo 'Held-out TEST has NOT been evaluated.'
