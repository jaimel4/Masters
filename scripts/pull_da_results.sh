#!/bin/bash
# Pull DA training artefacts from all three clusters into local experiments/da/<method>/outputs/.
# Safe to re-run; uses rsync with -a so it only transfers changed files.

set -euo pipefail

REPO=/Users/jaimekruger/Desktop/Learning/stroke-decision-engine
OUT_LENGAU=$REPO/experiments/da/_lengau_outputs
OUT_KAGGLE=$REPO/experiments/da/_kaggle_outputs
OUT_GCE=$REPO/experiments/da/_gce_outputs

mkdir -p "$OUT_LENGAU" "$OUT_KAGGLE" "$OUT_GCE"

echo "=== 1. Lengau ==="
# All method output dirs sit at ~/lustre/code/stroke-decision-engine/<method>_densenet121_lengau_v1/
rsync -av --include='*/' --include='*.json' --include='*.pth' --include='*.pdf' --include='*.png' --exclude='*' \
    lengau:'~/lustre/code/stroke-decision-engine/*_densenet121_lengau_v1/' "$OUT_LENGAU/" 2>&1 | tail -20
echo

echo "=== 2. Kaggle (DANN + ensembles) ==="
for slug in jaimekruger/rsna-cq500-dann-v2 jaimekruger/rsna-ich-ensemble-seed-789 jaimekruger/rsna-ich-ensemble-seed-1024; do
    name=$(basename "$slug")
    mkdir -p "$OUT_KAGGLE/$name"
    status=$(kaggle kernels status "$slug" 2>&1 | head -1 || true)
    echo "[$name] $status"
    if echo "$status" | grep -qE "COMPLETE|FINISHED|SUCCEEDED"; then
        kaggle kernels output "$slug" -p "$OUT_KAGGLE/$name" 2>&1 | tail -5
    fi
done
echo

echo "=== 3. GCE (CORAL, once running) ==="
gsutil -m cp -r "gs://stroke-thesis-data-1777893839/gce-results/*" "$OUT_GCE/" 2>&1 | tail -5 || echo "(no GCE results yet)"
echo

echo "=== Summary ==="
find "$OUT_LENGAU" "$OUT_KAGGLE" "$OUT_GCE" -type f \( -name '*.json' -o -name '*.pth' \) 2>/dev/null | sort
