#!/bin/bash

eval "$(conda shell.bash hook)"
conda activate acebench

MODELS=("qwen3:8b" "qwen3:14b" "qwen3:32b" "gemma4:31b")
CATEGORIES="normal special"
LANGUAGE="en"

for model in "${MODELS[@]}"; do
    echo "========================================="
    echo "Running: $model"
    echo "========================================="
    python generate.py --model "$model" --category $CATEGORIES --language $LANGUAGE
done

echo "All runs complete."
