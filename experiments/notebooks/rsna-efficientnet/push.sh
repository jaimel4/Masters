#!/usr/bin/env bash
# Push the RSNA Architecture Comparison + Winner Ablation notebook to Kaggle.
# Usage: bash push.sh
set -euo pipefail
cd "$(dirname "$0")"
echo "Pushing notebook to Kaggle..."
kaggle kernels push -p .
echo ""
echo "Check status with:"
echo "  kaggle kernels status jaimekruger/rsna-architecture-comparison"
