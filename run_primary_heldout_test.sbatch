#!/bin/bash
#SBATCH --job-name=judge-final-paired
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/judge-final-paired-%j.out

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
mkdir -p logs results

ollama serve > "logs/ollama-judge-final-${SLURM_JOB_ID}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT

ready=0
for _ in $(seq 1 45); do
    if python -c 'import http.client; c=http.client.HTTPConnection("127.0.0.1",8000,timeout=3); c.request("GET","/api/tags"); r=c.getresponse(); assert r.status == 200, f"HTTP {r.status}"; c.close()' >/dev/null 2>&1; then
        ready=1
        break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "Ollama exited; inspect logs/ollama-judge-final-${SLURM_JOB_ID}.log" >&2
        exit 1
    fi
    sleep 2
done
if [[ "$ready" -ne 1 ]]; then
    echo 'Ollama did not start at localhost:8000' >&2
    exit 1
fi
ollama list
python evaluate_primary_heldout_test.py
