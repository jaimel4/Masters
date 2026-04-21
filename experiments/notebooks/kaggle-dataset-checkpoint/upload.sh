#!/bin/bash
# Upload/update the checkpoint dataset to Kaggle

set -e

echo "Updating RSNA ICH checkpoint dataset..."
echo "Files to upload:"
ls -lh *.pth *.csv 2>/dev/null || true

# Create new version
kaggle datasets version -p . -m "Add aleatoric + ensemble_seed42 checkpoints, patient split cache" --dir-mode zip

echo "Done! Dataset updated: jaimekruger/rsna-ich-resnet50-checkpoint"
