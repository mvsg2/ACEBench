#!/bin/bash

eval "$(conda shell.bash hook)"
conda activate acebench

# Check for OpenAI key in .env file
if [ -f .env ]; then
    source <(grep -v '^#' .env | grep '=' | sed 's/ *= */=/')
fi

if [ -z "$GPT_AGENT_API_KEY" ]; then
    echo "ERROR: GPT_AGENT_API_KEY is not set."
    echo "Set it in your .env file or export it before running this script."
    exit 1
fi

echo "GPT_AGENT_API_KEY found. Starting agent benchmarks..."

MODELS=("qwen3:8b" "qwen3:14b" "qwen3:32b" "gemma4:31b")
CATEGORIES="agent"
LANGUAGE="en"

for model in "${MODELS[@]}"; do
    echo "========================================="
    echo "Running: $model"
    echo "========================================="
    python generate.py --model "$model" --category $CATEGORIES --language $LANGUAGE
done

echo "All agent runs complete."
