#!/bin/bash
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "=========================================="
echo "MemFolio evaluation"
echo "=========================================="

METHOD=memfolio_gpt4o_mini
DATASET=locomo
if [[ $# -gt 0 && "$1" != -* ]]; then
    METHOD="$1"
    shift
fi
if [[ $# -gt 0 && "$1" != -* ]]; then
    DATASET="$1"
    shift
fi

echo "Method: $METHOD"
echo "Dataset: $DATASET"
echo "=========================================="

python main.py -m "$METHOD" -d "$DATASET" "$@"
