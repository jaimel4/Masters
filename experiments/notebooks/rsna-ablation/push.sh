#!/bin/bash
# Push RSNA ablation notebook to Kaggle

set -e

NOTEBOOK_DIR="/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/experiments/notebooks/rsna-ablation"
KERNEL_ID="jaimekruger/rsna-ich-window-ablation"

echo "=================================================="
echo "Pushing RSNA Window Ablation to Kaggle"
echo "=================================================="
echo ""
echo "Notebook: RSNA_Window_Ablation.ipynb"
echo "Kernel ID: $KERNEL_ID"
echo ""

cd "$NOTEBOOK_DIR"

echo "Validating files..."
if [ ! -f "RSNA_Window_Ablation.ipynb" ]; then
    echo "ERROR: RSNA_Window_Ablation.ipynb not found"
    exit 1
fi

if [ ! -f "kernel-metadata.json" ]; then
    echo "ERROR: kernel-metadata.json not found"
    exit 1
fi

echo "  ✓ RSNA_Window_Ablation.ipynb"
echo "  ✓ kernel-metadata.json"
echo ""

echo "Pushing to Kaggle..."
kaggle kernels push

echo ""
echo "Checking status..."
sleep 2
kaggle kernels status "$KERNEL_ID"

echo ""
echo "=================================================="
echo "Push complete!"
echo "=================================================="
echo ""
echo "Monitor status:"
echo "  kaggle kernels status $KERNEL_ID"
echo ""
echo "View on Kaggle:"
echo "  https://www.kaggle.com/code/$KERNEL_ID"
echo ""
echo "Download outputs when complete:"
echo "  kaggle kernels output $KERNEL_ID -p /tmp/rsna-ablation-output/"
echo ""
