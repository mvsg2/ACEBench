#!/bin/bash
#SBATCH --job-name=ace-qwen3_32b-agent
#SBATCH --partition=gaudi
#SBATCH --qos=class_gaudi
#SBATCH --account=class_cse59827694spring2026
#SBATCH --nodes=1
#SBATCH --gres=gpu:hl225:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=ace-qwen3_32b-agent_%j.out
#SBATCH --error=ace-qwen3_32b-agent_%j.err
#SBATCH --exclusive

set -e
SCRIPT_DIR="${SLURM_SUBMIT_DIR}/SOL_env/qwen3_32b"
REPO_ROOT="${SLURM_SUBMIT_DIR}"
mkdir -p "$SCRIPT_DIR/logs"
exec > >(tee -a "$SCRIPT_DIR/logs/ace-qwen3_32b-agent_${SLURM_JOB_ID}.out") 2>&1
exec 2> >(tee -a "$SCRIPT_DIR/logs/ace-qwen3_32b-agent_${SLURM_JOB_ID}.err" >&2)

echo "========================================"
echo "=== ACEBench QWEN3_32B — Agent ==="
echo "========================================"
echo "Started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Model: Qwen/Qwen3-32B"
echo "Categories: agent"

# ── Hardware check ──
hl-smi || echo "hl-smi not available yet"

# ── Cache/environment setup ──
source /data/sse/gaudi/scripts/cache-redirects.sh /scratch/$USER
export APPTAINER_CACHEDIR="/scratch/$USER/apptainer_cache"
export APPTAINER_TMPDIR="/scratch/$USER/apptainer_tmp"
export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$HF_HOME"

# ── Model & server config ──
MODEL="Qwen/Qwen3-32B"
PORT=$((20000 + (SLURM_JOB_ID % 10000)))
MAX_MODEL_LEN=40960

GAUDI_BASE="/data/sse/gaudi"
CONTAINER="$GAUDI_BASE/containers/vllm-gaudi.sif"
VLLM_CD="$GAUDI_BASE/vllm-fork/.cd"
WORK_DIR="/scratch/$USER/gaudi_acebench_${SLURM_JOB_ID}"
mkdir -p "$WORK_DIR/logs"

# ── Cleanup function ──
SERVER_PID=""
cleanup() {
    [ -n "$SERVER_PID" ] && kill $SERVER_PID 2>/dev/null || true
    sleep 10
    [ -n "$SERVER_PID" ] && kill -0 $SERVER_PID 2>/dev/null && kill -9 $SERVER_PID 2>/dev/null || true
    fuser -k $PORT/tcp 2>/dev/null || true
    pkill -9 -f "vllm serve.*${PORT}" 2>/dev/null || true
    pkill -9 -f "apptainer exec.*vllm-gaudi" 2>/dev/null || true
    sleep 5
    for pid in $(hl-smi 2>/dev/null | grep -oP 'pid=\K[0-9]+' | sort -u); do
        kill -9 "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM

# ── Apptainer environment for vLLM-Gaudi ──
export APPTAINERENV_HF_HOME=/mnt/hf_cache
export APPTAINERENV_PT_HPU_LAZY_MODE=0
export APPTAINERENV_PT_HPU_ENABLE_LAZY_COLLECTIVES=True
export APPTAINERENV_VLLM_SKIP_WARMUP=True
export APPTAINERENV_VLLM_DELAYED_SAMPLING=True
export APPTAINERENV_PYTHONUNBUFFERED=1
export APPTAINERENV_VLLM_PROMPT_BS_BUCKET_MIN=1
export APPTAINERENV_VLLM_PROMPT_BS_BUCKET_STEP=32
export APPTAINERENV_VLLM_DECODE_BS_BUCKET_MIN=1
export APPTAINERENV_VLLM_DECODE_BS_BUCKET_STEP=32
export APPTAINERENV_VLLM_PROMPT_SEQ_BUCKET_MIN=128
export APPTAINERENV_VLLM_PROMPT_SEQ_BUCKET_STEP=256
export APPTAINERENV_VLLM_DECODE_BLOCK_BUCKET_MIN=128
export APPTAINERENV_VLLM_DECODE_BLOCK_BUCKET_STEP=256

check_server() { curl -s --connect-timeout 5 "http://localhost:${1}/health" > /dev/null 2>&1; return $?; }

# ── Start vLLM-Gaudi server ──
echo "=== Starting vLLM server (QWEN3_32B) ==="
cd "$VLLM_CD"
export APPTAINERENV_HABANA_VISIBLE_DEVICES=0,1,2,3
SERVER_LOG="$SCRIPT_DIR/logs/vllm_qwen3_32b_${SLURM_JOB_ID}.log"

apptainer exec \
    --bind /usr/lib64:/host-lib64 \
    --bind /usr/lib/habanalabs:/usr/lib/habanalabs \
    --bind /opt/habanalabs:/opt/habanalabs \
    --bind /usr/bin/shim_ctl:/usr/bin/shim_ctl \
    --bind "$HF_HOME:/mnt/hf_cache" \
    --bind "$(pwd):/workspace/.cd" \
    --bind "$WORK_DIR/logs:/var/log/habana_logs" \
    --pwd /workspace/.cd \
    --writable-tmpfs "$CONTAINER" \
    vllm serve "$MODEL" \
        --host 0.0.0.0 --port $PORT \
        --block-size 128 --dtype bfloat16 \
        --tensor-parallel-size 4 \
        --download-dir /mnt/hf_cache \
        --max-model-len $MAX_MODEL_LEN \
        --gpu-memory-utilization 0.85 \
        --use-padding-aware-scheduling \
        --max-num-seqs 4 \
        --max-num-prefill-seqs 2 \
        --num-scheduler-steps 1 \
        --disable-log-requests \
        --enable-auto-tool-choice --tool-call-parser hermes \
        --swap-space 16 \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

# ── Wait for server health ──
echo -n "Waiting for vLLM server..."
for i in $(seq 1 180); do
    if check_server "$PORT"; then
        echo " Ready! (${i}0s)"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo " FAILED!"
        tail -100 "$SERVER_LOG"
        echo "ERROR: vLLM server crashed during startup."
        exit 1
    fi
    echo -n "."
    sleep 10
done
if ! check_server "$PORT"; then
    echo " TIMEOUT!"
    tail -100 "$SERVER_LOG"
    echo "ERROR: vLLM server did not become healthy within timeout."
    exit 1
fi

# ── Setup Python environment ──
module load mamba/latest
set +e
source activate acebench 2>/dev/null
ACTIVATE_STATUS=$?
set -e
if [ $ACTIVATE_STATUS -ne 0 ]; then
    echo "Creating acebench conda environment..."
    mamba create -n acebench -c conda-forge python=3.11 -y
    source activate acebench
fi
cd "$REPO_ROOT"
pip install -r requirements.txt

# ── Set env vars for ACEBench ──
export VLLM_BASE_URL="http://localhost:${PORT}/v1"
export VLLM_API_KEY="dummy"

# Load .env if it exists (for GPT_AGENT_API_KEY, GPT_BASE_URL, etc.)
if [ -f "$REPO_ROOT/.env" ]; then
    set -a; source "$REPO_ROOT/.env"; set +a
fi

# GPT-4o-mini as user simulator for agent categories
# Requires GPT_AGENT_API_KEY and GPT_BASE_URL in .env or environment
if [ -z "$GPT_AGENT_API_KEY" ]; then
    echo "ERROR: GPT_AGENT_API_KEY not set. Agent categories need GPT-4o-mini access."
    echo "Set it in .env file or export it before submitting."
    exit 1
fi

# ── Run ACEBench inference ──
echo ""
echo "========================================"
echo "=== Running ACEBench generate.py ==="
echo "========================================"
echo "Model: Qwen/Qwen3-32B"
echo "Categories: agent"
echo "Language: en"
echo "Base URL: $VLLM_BASE_URL"
echo "Started at: $(date)"

python generate.py \
    --model Qwen/Qwen3-32B \
    --category agent \
    --language en \
    --num-threads 2 --user-model gpt-4o-mini-2024-07-18

echo ""
echo "========================================"
echo "=== ACEBench QWEN3_32B Agent Complete ==="
echo "========================================"
echo "Finished at: $(date)"
echo "Results saved to: $REPO_ROOT/result_all/result_en/Qwen_Qwen3-32B/"
