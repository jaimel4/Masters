"""Checkpoint management — SDK file checkpointing + Bash backstop snapshots."""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"


def setup_sdk_checkpointing() -> None:
    """Set environment variables required for SDK file checkpointing."""
    os.environ["CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING"] = "1"


def get_sdk_extra_args() -> dict[str, Any]:
    """Return extra_args dict for ClaudeAgentOptions to enable replay."""
    return {"replay-user-messages": None}


# --- Bash Backstop ---


def snapshot_files(task_id: str, file_paths: list[str]) -> Path:
    """
    Create a backup snapshot of listed files before a Bash-capable agent runs.

    Returns the snapshot directory path.
    """
    snap_dir = CHECKPOINT_DIR / task_id / datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    snap_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for fp in file_paths:
        src = Path(fp)
        if not src.exists():
            continue
        # Preserve relative path structure
        try:
            rel = src.resolve().relative_to(PROJECT_ROOT)
        except ValueError:
            rel = Path(src.name)
        dest = snap_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        manifest.append({"original": str(src), "backup": str(dest)})

    # Write manifest
    manifest_path = snap_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "task_id": task_id,
                "timestamp": datetime.now(UTC).isoformat(),
                "files": manifest,
            },
            f,
            indent=2,
        )

    return snap_dir


def list_snapshots(task_id: str) -> list[Path]:
    """List all snapshot directories for a task, newest first."""
    task_dir = CHECKPOINT_DIR / task_id
    if not task_dir.exists():
        return []
    snapshots = sorted(task_dir.iterdir(), reverse=True)
    return [s for s in snapshots if s.is_dir()]


def restore_snapshot(snapshot_dir: Path) -> list[str]:
    """
    Restore files from a snapshot back to their original locations.

    Returns list of restored file paths.
    """
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest.json in {snapshot_dir}")

    with open(manifest_path) as f:
        manifest = json.load(f)

    restored = []
    for entry in manifest.get("files", []):
        backup = Path(entry["backup"])
        original = Path(entry["original"])
        if backup.exists():
            original.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup, original)
            restored.append(str(original))

    return restored


def rewind_task(task_id: str, snapshot_index: int = 0) -> list[str]:
    """
    Rewind a task to a previous snapshot.

    Args:
        task_id: The task to rewind.
        snapshot_index: 0 = latest snapshot, 1 = second latest, etc.

    Returns list of restored file paths.
    """
    snapshots = list_snapshots(task_id)
    if not snapshots:
        raise ValueError(f"No snapshots found for task {task_id}")
    if snapshot_index >= len(snapshots):
        raise ValueError(
            f"Only {len(snapshots)} snapshots available, requested index {snapshot_index}"
        )
    return restore_snapshot(snapshots[snapshot_index])


def cleanup_snapshots(task_id: str, keep: int = 3) -> int:
    """Remove old snapshots, keeping the N most recent. Returns count removed."""
    snapshots = list_snapshots(task_id)
    removed = 0
    for snap in snapshots[keep:]:
        shutil.rmtree(snap)
        removed += 1
    # Remove task dir if empty
    task_dir = CHECKPOINT_DIR / task_id
    if task_dir.exists() and not any(task_dir.iterdir()):
        task_dir.rmdir()
    return removed


def store_checkpoint_ids(task_id: str, checkpoint_ids: list[str], session_id: str | None) -> None:
    """Persist SDK checkpoint IDs and session ID for a task."""
    meta_dir = CHECKPOINT_DIR / task_id
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_path = meta_dir / "sdk_checkpoints.json"
    with open(meta_path, "w") as f:
        json.dump(
            {
                "task_id": task_id,
                "checkpoint_ids": checkpoint_ids,
                "session_id": session_id,
                "updated_at": datetime.now(UTC).isoformat(),
            },
            f,
            indent=2,
        )


def load_checkpoint_ids(task_id: str) -> dict[str, Any]:
    """Load stored SDK checkpoint data for a task."""
    meta_path = CHECKPOINT_DIR / task_id / "sdk_checkpoints.json"
    if not meta_path.exists():
        return {"task_id": task_id, "checkpoint_ids": [], "session_id": None}
    with open(meta_path) as f:
        return json.load(f)
