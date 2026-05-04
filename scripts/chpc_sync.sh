#!/usr/bin/env bash
# Sync the repo to CHPC Lengau using the .rsync-exclude-chpc filter.
#
# Usage:
#   scripts/chpc_sync.sh              # push repo
#   scripts/chpc_sync.sh checkpoints  # push only *.pth + CSV from the kaggle dataset folder
#   scripts/chpc_sync.sh data-cq500   # push data/cq500/ (if present locally)
#   scripts/chpc_sync.sh dry          # dry run of repo push
#
# Assumes `Host lengau` is configured in ~/.ssh/config and key auth works.

set -euo pipefail

REMOTE="lengau:~/lustre"
REPO_DEST="${REMOTE}/code/stroke-decision-engine/"
CKPT_DEST="${REMOTE}/checkpoints/"
DATA_DEST="${REMOTE}/data/"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXCLUDES="${HERE}/.rsync-exclude-chpc"

cmd=${1:-repo}

case "$cmd" in
    repo|"")
        rsync -avz --delete-excluded --exclude-from="$EXCLUDES" \
              "$HERE/" "$REPO_DEST"
        ;;
    dry)
        rsync -avz --dry-run --exclude-from="$EXCLUDES" \
              "$HERE/" "$REPO_DEST"
        ;;
    checkpoints)
        rsync -avz --progress \
              "$HERE/experiments/notebooks/kaggle-dataset-checkpoint/"*.pth \
              "$HERE/experiments/notebooks/kaggle-dataset-checkpoint/rsna_patient_splits.csv" \
              "$CKPT_DEST"
        ;;
    data-cq500)
        if [ ! -d "$HERE/data/cq500" ]; then
            echo "error: $HERE/data/cq500 not found locally" >&2
            exit 1
        fi
        rsync -avz --progress "$HERE/data/cq500/" "${DATA_DEST}cq500/"
        ;;
    *)
        echo "Unknown command: $cmd" >&2
        echo "Usage: $0 [repo|dry|checkpoints|data-cq500]" >&2
        exit 1
        ;;
esac
