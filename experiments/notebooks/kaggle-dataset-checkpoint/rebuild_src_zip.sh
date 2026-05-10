#!/bin/bash
# Rebuild src.zip with the current repo's experiments/{ml_training,da,fl}
# + src/stroke_engine/ml/ modules. Produces a ~100 KB zip that Kaggle
# notebooks extract into /kaggle/input/.../src/src/ on mount (the double-
# src/ nesting is Kaggle behaviour; notebooks account for it).
#
# Run from this directory:
#   cd experiments/notebooks/kaggle-dataset-checkpoint && ./rebuild_src_zip.sh
#
# After running, push a new dataset version:
#   kaggle datasets version -p . -m "Refresh src.zip with <reason>"

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
STAGING="$HERE/_stage_src"

if [ -d "$STAGING" ]; then
    rm -rf "$STAGING"
fi
mkdir -p "$STAGING/experiments/ml_training"
mkdir -p "$STAGING/experiments/da"
mkdir -p "$STAGING/experiments/fl"
mkdir -p "$STAGING/stroke_engine/ml/da"

# Package markers
touch "$STAGING/experiments/__init__.py"
touch "$STAGING/experiments/ml_training/__init__.py"
touch "$STAGING/experiments/da/__init__.py"
touch "$STAGING/experiments/fl/__init__.py"
touch "$STAGING/stroke_engine/__init__.py"
touch "$STAGING/stroke_engine/ml/__init__.py"
touch "$STAGING/stroke_engine/ml/da/__init__.py"

# experiments/ml_training
cp "$REPO_ROOT/experiments/ml_training/datasets.py" "$STAGING/experiments/ml_training/"
cp "$REPO_ROOT/experiments/ml_training/models.py" "$STAGING/experiments/ml_training/"

# experiments/da per method
for m in coral dann shot tent cotta finetune; do
    mkdir -p "$STAGING/experiments/da/$m"
    touch "$STAGING/experiments/da/$m/__init__.py"
    cp "$REPO_ROOT/experiments/da/$m/run_$m.py" "$STAGING/experiments/da/$m/"
done

# experiments/fl
cp "$REPO_ROOT/experiments/fl/run_fl.py" "$STAGING/experiments/fl/"

# stroke_engine/ml
cp "$REPO_ROOT/src/stroke_engine/ml/platform.py" "$STAGING/stroke_engine/ml/"
cp "$REPO_ROOT/src/stroke_engine/ml/federated.py" "$STAGING/stroke_engine/ml/" 2>/dev/null || true
# DA modules (all .py)
cp "$REPO_ROOT/src/stroke_engine/ml/da/"*.py "$STAGING/stroke_engine/ml/da/"

# Build the zip
rm -f "$HERE/src.zip"
(cd "$STAGING" && zip -qr "$HERE/src.zip" . -x "*__pycache__*")
SIZE_KB=$(du -k "$HERE/src.zip" | cut -f1)

# Clean up staging dir so `kaggle datasets version --dir-mode zip` doesn't
# collide with the manual src.zip (session 33 gotcha).
rm -rf "$STAGING"

echo "Wrote $HERE/src.zip (${SIZE_KB} KB)"
echo "Contents:"
unzip -l "$HERE/src.zip" | head -20
