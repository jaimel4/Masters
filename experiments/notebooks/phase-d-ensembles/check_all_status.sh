#!/bin/bash
# Check status of all Phase D ensemble notebooks

echo "Phase D Deep Ensemble Status Check"
echo "=================================="
echo ""

SEEDS=(123 456 789 1024)

for seed in "${SEEDS[@]}"; do
    echo "Seed $seed:"
    kaggle kernels status "jaimekruger/rsna-ich-ensemble-seed-$seed" 2>&1 | grep -E "(complete|running|error|queued)" || echo "  Not found or not pushed yet"
    echo ""
done

echo "=================================="
echo "To push all notebooks:"
echo "  cd $(dirname "$0")"
echo "  for seed in 123 456 789 1024; do"
echo "    kaggle kernels push -p . -m kernel-metadata-seed-\$seed.json"
echo "  done"
