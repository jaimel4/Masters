#!/bin/bash
# Upload/update the checkpoint dataset to Kaggle

set -e

echo "Updating RSNA ICH checkpoint dataset..."
echo "Files to upload:"
ls -lh best_*.pth

# Create new version
kaggle datasets version -p . -m "Add DenseNet-121 checkpoint (AUROC 0.9732)" --dir-mode zip

echo "Done! Dataset updated: jaimekruger/rsna-ich-resnet50-checkpoint"
