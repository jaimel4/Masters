#!/bin/bash
# Drain Kaggle push queue: try each staging dir in order; push succeeds if
# there's a free GPU slot, fails loudly otherwise.  Retries every 10 min
# until all succeed.  Run with `nohup ./push_queue.sh > push_queue.log 2>&1 &`.
set -u

ROOT="$(cd "$(dirname "$0")" && pwd)"

# In order: fast methods first (TENT/CoTTA ~1h each), then slower (CORAL/SHOT ~3h),
# then seed 1024 (~6h).
QUEUE=(
    "$ROOT/da-tent"
    "$ROOT/da-cotta"
    "$ROOT/da-coral"
    "$ROOT/da-shot"
    "$ROOT/phase-d-ensembles/_push_seed_1024"
)

pushed=()
while [ ${#pushed[@]} -lt ${#QUEUE[@]} ]; do
    for dir in "${QUEUE[@]}"; do
        # Skip if already pushed
        if [[ " ${pushed[@]:-} " =~ " $dir " ]]; then
            continue
        fi
        echo "[$(date +%H:%M:%S)] attempting push: $dir"
        output=$(kaggle kernels push -p "$dir" 2>&1)
        echo "$output" | tail -2
        if echo "$output" | grep -q "successfully pushed"; then
            pushed+=("$dir")
            echo "[$(date +%H:%M:%S)] PUSHED: $dir  (${#pushed[@]}/${#QUEUE[@]} done)"
        elif echo "$output" | grep -q "Maximum batch GPU session"; then
            echo "[$(date +%H:%M:%S)] BLOCKED on GPU slots; will retry"
        else
            echo "[$(date +%H:%M:%S)] UNEXPECTED error — stopping"
            exit 1
        fi
        sleep 3
    done
    if [ ${#pushed[@]} -lt ${#QUEUE[@]} ]; then
        echo "[$(date +%H:%M:%S)] ${#pushed[@]}/${#QUEUE[@]} pushed; sleeping 600s before retry"
        sleep 600
    fi
done

echo "[$(date +%H:%M:%S)] All ${#QUEUE[@]} kernels pushed."
