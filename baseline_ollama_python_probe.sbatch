#!/bin/bash
#SBATCH --job-name=judge-ollama
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/ollama-baseline-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Use the installed Great Lakes Ollama module, not vLLM.
module load mamba/py3.11
module load ollama/0.24.0
source .venv/bin/activate

# Match the model location used when qwen2.5:7b-instruct was downloaded.
export OLLAMA_MODELS="$HOME/.ollama/models"
export OLLAMA_HOST="127.0.0.1:8000"
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_CONTEXT_LENGTH=8192

# Bypass campus proxy for requests to the local model API.
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"

# Keep provider credentials out of this local-only job.
unset OPENAI_API_KEY OPENROUTER_API_KEY OR_KEY OPENAI_PERSONAL_KEY || true
mkdir -p logs results

# Start Ollama on the same GPU node as the Python baseline.
ollama serve > "logs/ollama-server-${SLURM_JOB_ID}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT

# Ollama uses /api/tags (not the vLLM /health endpoint).
# Probe with Python stdlib to avoid the cluster curl/libcurl error.
# http.client connects directly without using HTTP_PROXY.
ready=0
for _ in $(seq 1 30); do
    if python -c 'import http.client; c=http.client.HTTPConnection("127.0.0.1", 8000, timeout=3); c.request("GET", "/api/tags"); r=c.getresponse(); assert r.status == 200, f"HTTP {r.status}"; c.close()' \
        > /dev/null 2> "logs/ollama-probe-${SLURM_JOB_ID}.err"; then
        ready=1
        break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo 'Ollama stopped before becoming ready. Check the server log.' >&2
        exit 1
    fi
    sleep 2
done
if [ "$ready" -ne 1 ]; then
    echo 'Ollama was not ready. Last Python HTTP probe error:' >&2
    cat "logs/ollama-probe-${SLURM_JOB_ID}.err" >&2 || true
    echo 'Check the server log, too.' >&2
    exit 1
fi

echo 'Local Ollama API is ready.'
echo 'Available local models:'
ollama list

# problem.py already points to http://127.0.0.1:8000/v1.
# --model overrides the previous vLLM model identifier.
python judge_baseline.py \
    --split dev \
    --turn 1 \
    --max-pairs 8 \
    --model qwen2.5:7b-instruct \
    --output "results/baseline_ollama_dev_${SLURM_JOB_ID}.json"

echo 'GPU status after baseline:'
nvidia-smi
