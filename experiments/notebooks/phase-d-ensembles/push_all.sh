#!/bin/bash
# Push all Phase D ensemble notebooks to Kaggle with 5s delays

set -e

cd "$(dirname "$0")"

SEEDS=(123 456 789 1024)

echo "Pushing all Phase D ensemble notebooks to Kaggle..."
echo "===================================================="
echo ""

for seed in "${SEEDS[@]}"; do
    echo "Pushing seed $seed..."
    kaggle kernels push -p . -m "kernel-metadata-seed-$seed.json"
    echo ""
    if [ "$seed" != "1024" ]; then
        echo "Waiting 5s before next push..."
        sleep 5
    fi
done

echo "===================================================="
echo "All notebooks pushed!"
echo ""
echo "Check status with:"
echo "  ./check_all_status.sh"
echo ""
echo "Or individually:"
for seed in "${SEEDS[@]}"; do
    echo "  kaggle kernels status jaimekruger/rsna-ich-ensemble-seed-$seed"
done
