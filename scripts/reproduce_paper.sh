#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${1:-../data}"
RESULTS_DIR="${2:-runs/paper-replay}"
WORKERS="${3:-4}"
REFERENCE="${DATA_DIR}/paper_8b"

python evaluate.py "${REFERENCE}/top1.jsonl" \
  --protocol top1 --workers "${WORKERS}" \
  --expect-counts "${REFERENCE}/expected_counts.json" \
  --output "${RESULTS_DIR}/top1.json"

python evaluate.py "${REFERENCE}/candidates_k4.jsonl" \
  --protocol rerank4 --workers "${WORKERS}" \
  --expect-counts "${REFERENCE}/expected_counts.json" \
  --expect-selection "${REFERENCE}/expected_selection.jsonl" \
  --selection-output "${RESULTS_DIR}/selected_k4.jsonl" \
  --output "${RESULTS_DIR}/rerank4.json"
