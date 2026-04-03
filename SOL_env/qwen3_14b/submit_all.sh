#!/bin/bash
# Submit all ACEBench jobs for qwen3_14b
# Usage: ./SOL_env/qwen3_14b/submit_all.sh [normal_special|agent|all]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

JOB_TYPE="${1:-all}"

if [ "$JOB_TYPE" = "normal_special" ] || [ "$JOB_TYPE" = "all" ]; then
    echo "Submitting qwen3_14b normal+special..."
    sbatch SOL_env/qwen3_14b/run_normal_special.sh
fi

if [ "$JOB_TYPE" = "agent" ] || [ "$JOB_TYPE" = "all" ]; then
    echo "Submitting qwen3_14b agent..."
    sbatch SOL_env/qwen3_14b/run_agent.sh
fi
