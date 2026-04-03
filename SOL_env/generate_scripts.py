#!/usr/bin/env python3
"""Generate SLURM scripts for running ACEBench on ASU SOL Gaudi2 cluster.

Creates per-model directories with SLURM job scripts that:
1. Start a vLLM-Gaudi server via Apptainer
2. Run ACEBench generate.py against the server
3. Clean up HPU resources

Usage:
    python SOL_env/generate_scripts.py          # Generate all directories
    python SOL_env/generate_scripts.py --dry-run # Preview what would be created
"""

import argparse
import os
import stat
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Configuration ───────────────────────────────────────────────────────────

SLURM_ACCOUNT = "class_cse59827694spring2026"

# Categories for each job type
NORMAL_SPECIAL_CATEGORIES = "normal special"
AGENT_CATEGORIES = "agent"

# Hardware configs per model
MODELS = {
    "qwen3_8b": {
        "hf_model": "Qwen/Qwen3-8B",
        "hpus": 2,
        "gres": "gpu:hl225:2",
        "cpus": 24,
        "mem": "160G",
        "tp": 1,
        "agent_hpus": "0",
        "max_num_seqs": 16,
        "max_num_prefill_seqs": 8,
        "gpu_mem_util": "0.85",
        "wait_iters": 90,
    },
    "qwen3_14b": {
        "hf_model": "Qwen/Qwen3-14B",
        "hpus": 2,
        "gres": "gpu:hl225:2",
        "cpus": 24,
        "mem": "160G",
        "tp": 2,
        "agent_hpus": "0,1",
        "max_num_seqs": 8,
        "max_num_prefill_seqs": 4,
        "gpu_mem_util": "0.85",
        "wait_iters": 120,
    },
    "qwen3_32b": {
        "hf_model": "Qwen/Qwen3-32B",
        "hpus": 4,
        "gres": "gpu:hl225:4",
        "cpus": 48,
        "mem": "256G",
        "tp": 4,
        "agent_hpus": "0,1,2,3",
        "max_num_seqs": 4,
        "max_num_prefill_seqs": 2,
        "gpu_mem_util": "0.85",
        "wait_iters": 180,
    },
    # Gemma4 placeholder — update hf_model and hardware when model ID is known
    # "gemma4": {
    #     "hf_model": "google/gemma-4-XXXX",
    #     "hpus": 4,
    #     "gres": "gpu:hl225:4",
    #     "cpus": 48,
    #     "mem": "256G",
    #     "tp": 4,
    #     "agent_hpus": "0,1,2,3",
    #     "max_num_seqs": 4,
    #     "max_num_prefill_seqs": 2,
    #     "gpu_mem_util": "0.85",
    #     "wait_iters": 180,
    # },
}

# Time limits per (model, job_type)
TIME_LIMITS = {
    ("qwen3_8b", "normal_special"): "6:00:00",
    ("qwen3_8b", "agent"): "8:00:00",
    ("qwen3_14b", "normal_special"): "8:00:00",
    ("qwen3_14b", "agent"): "10:00:00",
    ("qwen3_32b", "normal_special"): "10:00:00",
    ("qwen3_32b", "agent"): "12:00:00",
    # ("gemma4", "normal_special"): "10:00:00",
    # ("gemma4", "agent"): "12:00:00",
}

# ─── SLURM Script Template ──────────────────────────────────────────────────


def generate_run_script(model_key: str, job_type: str) -> str:
    """Generate a SLURM script for a specific model and job type.

    Args:
        model_key: Key in MODELS dict (e.g., 'qwen3_8b')
        job_type: 'normal_special' or 'agent'
    """
    hw = MODELS[model_key]
    time_limit = TIME_LIMITS[(model_key, job_type)]
    hf_model = hw["hf_model"]
    short_name = model_key.upper()

    if job_type == "normal_special":
        categories = NORMAL_SPECIAL_CATEGORIES
        job_desc = "Normal+Special"
        needs_user_model = False
    else:
        categories = AGENT_CATEGORIES
        job_desc = "Agent"
        needs_user_model = True

    job_name = f"ace-{model_key}-{job_type}"

    # User model setup for agent categories
    user_model_section = ""
    user_model_arg = ""
    if needs_user_model:
        user_model_section = """
# GPT-4o-mini as user simulator for agent categories
# Requires GPT_AGENT_API_KEY and GPT_BASE_URL in .env or environment
if [ -z "$GPT_AGENT_API_KEY" ]; then
    echo "ERROR: GPT_AGENT_API_KEY not set. Agent categories need GPT-4o-mini access."
    echo "Set it in .env file or export it before submitting."
    exit 1
fi
"""
        user_model_arg = " --user-model gpt-4o-mini-2024-07-18"

    return f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition=gaudi
#SBATCH --qos=class_gaudi
#SBATCH --account={SLURM_ACCOUNT}
#SBATCH --nodes=1
#SBATCH --gres={hw['gres']}
#SBATCH --cpus-per-task={hw['cpus']}
#SBATCH --mem={hw['mem']}
#SBATCH --time={time_limit}
#SBATCH --output={job_name}_%j.out
#SBATCH --error={job_name}_%j.err
#SBATCH --exclusive

set -e
SCRIPT_DIR="${{SLURM_SUBMIT_DIR}}/SOL_env/{model_key}"
REPO_ROOT="${{SLURM_SUBMIT_DIR}}"
mkdir -p "$SCRIPT_DIR/logs"
exec > >(tee -a "$SCRIPT_DIR/logs/{job_name}_${{SLURM_JOB_ID}}.out") 2>&1
exec 2> >(tee -a "$SCRIPT_DIR/logs/{job_name}_${{SLURM_JOB_ID}}.err" >&2)

echo "========================================"
echo "=== ACEBench {short_name} — {job_desc} ==="
echo "========================================"
echo "Started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Model: {hf_model}"
echo "Categories: {categories}"

# ── Hardware check ──
hl-smi || echo "hl-smi not available yet"

# ── Cache/environment setup ──
source /data/sse/gaudi/scripts/cache-redirects.sh /scratch/$USER
export APPTAINER_CACHEDIR="/scratch/$USER/apptainer_cache"
export APPTAINER_TMPDIR="/scratch/$USER/apptainer_tmp"
export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$HF_HOME"

# ── Model & server config ──
MODEL="{hf_model}"
PORT=$((20000 + (SLURM_JOB_ID % 10000)))
MAX_MODEL_LEN=40960

GAUDI_BASE="/data/sse/gaudi"
CONTAINER="$GAUDI_BASE/containers/vllm-gaudi.sif"
VLLM_CD="$GAUDI_BASE/vllm-fork/.cd"
WORK_DIR="/scratch/$USER/gaudi_acebench_${{SLURM_JOB_ID}}"
mkdir -p "$WORK_DIR/logs"

# ── Cleanup function ──
SERVER_PID=""
cleanup() {{
    [ -n "$SERVER_PID" ] && kill $SERVER_PID 2>/dev/null || true
    sleep 10
    [ -n "$SERVER_PID" ] && kill -0 $SERVER_PID 2>/dev/null && kill -9 $SERVER_PID 2>/dev/null || true
    fuser -k $PORT/tcp 2>/dev/null || true
    pkill -9 -f "vllm serve.*${{PORT}}" 2>/dev/null || true
    pkill -9 -f "apptainer exec.*vllm-gaudi" 2>/dev/null || true
    sleep 5
    for pid in $(hl-smi 2>/dev/null | grep -oP 'pid=\\K[0-9]+' | sort -u); do
        kill -9 "$pid" 2>/dev/null || true
    done
}}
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

check_server() {{ curl -s --connect-timeout 5 "http://localhost:${{1}}/health" > /dev/null 2>&1; return $?; }}

# ── Start vLLM-Gaudi server ──
echo "=== Starting vLLM server ({short_name}) ==="
cd "$VLLM_CD"
export APPTAINERENV_HABANA_VISIBLE_DEVICES={hw['agent_hpus']}
SERVER_LOG="$SCRIPT_DIR/logs/vllm_{model_key}_${{SLURM_JOB_ID}}.log"

apptainer exec \\
    --bind /usr/lib64:/host-lib64 \\
    --bind /usr/lib/habanalabs:/usr/lib/habanalabs \\
    --bind /opt/habanalabs:/opt/habanalabs \\
    --bind /usr/bin/shim_ctl:/usr/bin/shim_ctl \\
    --bind "$HF_HOME:/mnt/hf_cache" \\
    --bind "$(pwd):/workspace/.cd" \\
    --bind "$WORK_DIR/logs:/var/log/habana_logs" \\
    --pwd /workspace/.cd \\
    --writable-tmpfs "$CONTAINER" \\
    vllm serve "$MODEL" \\
        --host 0.0.0.0 --port $PORT \\
        --block-size 128 --dtype bfloat16 \\
        --tensor-parallel-size {hw['tp']} \\
        --download-dir /mnt/hf_cache \\
        --max-model-len $MAX_MODEL_LEN \\
        --gpu-memory-utilization {hw['gpu_mem_util']} \\
        --use-padding-aware-scheduling \\
        --max-num-seqs {hw['max_num_seqs']} \\
        --max-num-prefill-seqs {hw['max_num_prefill_seqs']} \\
        --num-scheduler-steps 1 \\
        --disable-log-requests \\
        --enable-auto-tool-choice --tool-call-parser hermes \\
        --swap-space 16 \\
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

# ── Wait for server health ──
echo -n "Waiting for vLLM server..."
for i in $(seq 1 {hw['wait_iters']}); do
    if check_server "$PORT"; then
        echo " Ready! (${{i}}0s)"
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
source activate acebench 2>/dev/null || {{ mamba create -n acebench -c conda-forge python=3.11 -y; source activate acebench; }}
cd "$REPO_ROOT"
pip install -r requirements.txt 2>/dev/null || true

# ── Set env vars for ACEBench ──
export VLLM_BASE_URL="http://localhost:${{PORT}}/v1"
export VLLM_API_KEY="dummy"

# Load .env if it exists (for GPT_AGENT_API_KEY, GPT_BASE_URL, etc.)
if [ -f "$REPO_ROOT/.env" ]; then
    set -a; source "$REPO_ROOT/.env"; set +a
fi
{user_model_section}
# ── Run ACEBench inference ──
echo ""
echo "========================================"
echo "=== Running ACEBench generate.py ==="
echo "========================================"
echo "Model: {hf_model}"
echo "Categories: {categories}"
echo "Language: en"
echo "Base URL: $VLLM_BASE_URL"
echo "Started at: $(date)"

python generate.py \\
    --model {hf_model} \\
    --category {categories} \\
    --language en \\
    --num-threads 2{user_model_arg}

echo ""
echo "========================================"
echo "=== ACEBench {short_name} {job_desc} Complete ==="
echo "========================================"
echo "Finished at: $(date)"
echo "Results saved to: $REPO_ROOT/result_all/result_en/{hf_model.replace('/', '_')}/"
"""


def generate_submit_all(model_key: str) -> str:
    """Generate submit_all.sh that submits both jobs for a model."""
    return f"""#!/bin/bash
# Submit all ACEBench jobs for {model_key}
# Usage: ./SOL_env/{model_key}/submit_all.sh [normal_special|agent|all]

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

JOB_TYPE="${{1:-all}}"

if [ "$JOB_TYPE" = "normal_special" ] || [ "$JOB_TYPE" = "all" ]; then
    echo "Submitting {model_key} normal+special..."
    sbatch SOL_env/{model_key}/run_normal_special.sh
fi

if [ "$JOB_TYPE" = "agent" ] || [ "$JOB_TYPE" = "all" ]; then
    echo "Submitting {model_key} agent..."
    sbatch SOL_env/{model_key}/run_agent.sh
fi
"""


# ─── Main ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Generate ACEBench SLURM scripts for SOL Gaudi2")
    parser.add_argument("--dry-run", action="store_true", help="Preview without creating files")
    args = parser.parse_args()

    created = []

    for model_key in MODELS:
        model_dir = os.path.join(SCRIPT_DIR, model_key)

        if args.dry_run:
            print(f"\n[DRY RUN] Would create directory: {model_dir}/")
        else:
            os.makedirs(model_dir, exist_ok=True)
            os.makedirs(os.path.join(model_dir, "logs"), exist_ok=True)

        # Generate run scripts for each job type
        for job_type in ["normal_special", "agent"]:
            script_name = f"run_{job_type}.sh"
            script_path = os.path.join(model_dir, script_name)
            content = generate_run_script(model_key, job_type)

            if args.dry_run:
                print(f"  [DRY RUN] Would create: {script_name}")
            else:
                with open(script_path, "w") as f:
                    f.write(content)
                os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IXUSR | stat.S_IXGRP)
                created.append(script_path)

        # Generate submit_all.sh
        submit_path = os.path.join(model_dir, "submit_all.sh")
        submit_content = generate_submit_all(model_key)

        if args.dry_run:
            print(f"  [DRY RUN] Would create: submit_all.sh")
        else:
            with open(submit_path, "w") as f:
                f.write(submit_content)
            os.chmod(submit_path, os.stat(submit_path).st_mode | stat.S_IXUSR | stat.S_IXGRP)
            created.append(submit_path)

    if not args.dry_run:
        print(f"\nGenerated {len(created)} files across {len(MODELS)} model directories:")
        for f in created:
            rel = os.path.relpath(f, os.path.join(SCRIPT_DIR, ".."))
            print(f"  {rel}")
    else:
        total = len(MODELS) * 3  # 2 run scripts + 1 submit_all per model
        print(f"\n[DRY RUN] Would create {total} files across {len(MODELS)} model directories.")


if __name__ == "__main__":
    main()
