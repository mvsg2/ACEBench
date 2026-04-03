#!/bin/bash
#SBATCH --job-name=gaudi-check-ace
#SBATCH --partition=gaudi
#SBATCH --qos=class_gaudi
#SBATCH --account=class_cse59827694spring2026
#SBATCH --gres=gpu:hl225:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=00:15:00
#SBATCH --output=gaudi-check-ace_%j.out
#SBATCH --error=gaudi-check-ace_%j.err

# ========================================
# Gaudi Environment Diagnostic for ACEBench
# ========================================
# Run FIRST to verify SOL Gaudi2 environment before experiments.
# Usage: sbatch SOL_env/gaudi_setup_check.sh
# ========================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$SCRIPT_DIR/logs"

echo "========================================"
echo "=== Gaudi Environment Diagnostic ==="
echo "========================================"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo ""

# Step 1: Hardware
echo "=== Step 1: Hardware Detection ==="
if command -v hl-smi &> /dev/null; then
    echo "hl-smi found at: $(which hl-smi)"
    hl-smi
else
    echo "hl-smi: NOT IN PATH"
    find /opt /usr/local /usr -name "hl-smi" 2>/dev/null | head -5 || echo "Not found"
fi
echo ""

echo "Device files:"
ls -la /dev/accel* 2>/dev/null || echo "  No /dev/accel devices"
ls -la /dev/hl* 2>/dev/null || echo "  No /dev/hl devices"
echo ""

# Step 2: Container
echo "=== Step 2: Container Runtime ==="
which apptainer 2>&1 || which singularity 2>&1 || echo "No container runtime found"
echo ""

CONTAINER="/data/sse/gaudi/containers/vllm-gaudi.sif"
if [ -f "$CONTAINER" ]; then
    echo "vLLM-Gaudi container: FOUND ($CONTAINER)"
    ls -lh "$CONTAINER"
else
    echo "vLLM-Gaudi container: NOT FOUND at $CONTAINER"
fi
echo ""

# Step 3: vLLM fork
VLLM_CD="/data/sse/gaudi/vllm-fork/.cd"
if [ -d "$VLLM_CD" ]; then
    echo "vLLM fork .cd dir: FOUND ($VLLM_CD)"
else
    echo "vLLM fork .cd dir: NOT FOUND at $VLLM_CD"
fi
echo ""

# Step 4: Conda / Python
echo "=== Step 3: Python Environment ==="
module load mamba/latest 2>/dev/null
if command -v conda &> /dev/null; then
    echo "Conda found: $(which conda)"
    conda env list 2>&1 | head -10
else
    echo "Conda not available"
fi
echo ""

# Step 5: Network (needed for GPT-4o-mini user model in agent categories)
echo "=== Step 4: Network Connectivity ==="
echo -n "OpenAI API reachable: "
curl -s --connect-timeout 5 -o /dev/null -w "%{http_code}" https://api.openai.com/v1/models 2>/dev/null || echo "FAILED"
echo ""

echo -n "HuggingFace Hub reachable: "
curl -s --connect-timeout 5 -o /dev/null -w "%{http_code}" https://huggingface.co 2>/dev/null || echo "FAILED"
echo ""

# Step 6: HF cache
echo "=== Step 5: HF Cache ==="
HF_CACHE="/scratch/$USER/hf_cache"
if [ -d "$HF_CACHE" ]; then
    echo "HF cache exists: $HF_CACHE"
    echo "Cached models:"
    ls "$HF_CACHE/hub/models--*" -d 2>/dev/null | sed 's/.*models--/  /' || echo "  (none)"
else
    echo "HF cache not yet created: $HF_CACHE"
fi
echo ""

# Summary
echo "========================================"
echo "=== Diagnostic Summary ==="
echo "========================================"

HAS_HLSMI=false; command -v hl-smi &> /dev/null && HAS_HLSMI=true
HAS_DEVICES=false; { [ -e /dev/accel0 ] || [ -e /dev/hl0 ]; } && HAS_DEVICES=true
HAS_CONTAINER=false; [ -f "$CONTAINER" ] && HAS_CONTAINER=true

echo "hl-smi available:      $HAS_HLSMI"
echo "Device files exist:    $HAS_DEVICES"
echo "vLLM container found:  $HAS_CONTAINER"
echo ""

if [ "$HAS_HLSMI" = true ] && [ "$HAS_DEVICES" = true ] && [ "$HAS_CONTAINER" = true ]; then
    echo "STATUS: Ready to run ACEBench experiments!"
    echo "Next: ./SOL_env/{model}/submit_all.sh"
else
    echo "STATUS: Some components missing — check above for details"
fi

echo ""
echo "=== Diagnostic Complete ==="

# Move logs
if [ -n "$SLURM_SUBMIT_DIR" ] && [ -n "$SLURM_JOB_ID" ]; then
    mv "$SLURM_SUBMIT_DIR/gaudi-check-ace_${SLURM_JOB_ID}.out" "$SCRIPT_DIR/logs/" 2>/dev/null || true
    mv "$SLURM_SUBMIT_DIR/gaudi-check-ace_${SLURM_JOB_ID}.err" "$SCRIPT_DIR/logs/" 2>/dev/null || true
fi
