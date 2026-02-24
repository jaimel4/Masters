"""Task queue with file-based persistence, fcntl locking, and cycle detection."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

QUEUE_PATH = Path(__file__).parent / "task_queue.json"


@dataclass
class Task:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    description: str = ""
    agent: str = ""
    status: str = "pending"  # pending | in_progress | completed | failed
    depends_on: list[str] = field(default_factory=list)
    created_by: str = ""
    priority: int = 0  # higher = more urgent
    task_type: str = "generic"  # generic | research | writing | code | review
    attempts: int = 0
    max_attempts: int = 3
    last_error: str = ""
    result: str = ""
    artifacts: list[str] = field(default_factory=list)
    run_id: str = ""
    checkpoint_ids: list[str] = field(default_factory=list)
    session_id: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    completed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Task:
        # Handle unknown fields gracefully
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


class TaskQueue:
    """File-backed task queue with fcntl locking and atomic writes."""

    def __init__(self, path: Path | None = None):
        self.path = path or QUEUE_PATH

    def _read_raw(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path) as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                return []
        if isinstance(data, list):
            return data
        return data.get("tasks", [])

    def _write_raw(self, tasks: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp", prefix=".tq_")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump({"tasks": tasks}, f, indent=2)
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def _lock_path(self) -> Path:
        return self.path.with_suffix(".lock")

    def _locked(self, mode: int = fcntl.LOCK_EX):
        """Context manager for file-level locking."""
        return _FileLock(self._lock_path(), mode)

    # --- CRUD ---

    def add(self, task: Task) -> Task:
        with self._locked():
            tasks = self._read_raw()
            # Ensure unique ID
            existing_ids = {t["id"] for t in tasks}
            while task.id in existing_ids:
                task.id = uuid.uuid4().hex[:8]
            tasks.append(task.to_dict())
            self._write_raw(tasks)
        return task

    def get(self, task_id: str) -> Task | None:
        with self._locked(fcntl.LOCK_SH):
            for t in self._read_raw():
                if t["id"] == task_id:
                    return Task.from_dict(t)
        return None

    def update(self, task_id: str, **kwargs: Any) -> Task | None:
        with self._locked():
            tasks = self._read_raw()
            for i, t in enumerate(tasks):
                if t["id"] == task_id:
                    t.update(kwargs)
                    if kwargs.get("status") == "completed" and not t.get("completed_at"):
                        t["completed_at"] = datetime.now(UTC).isoformat()
                    tasks[i] = t
                    self._write_raw(tasks)
                    return Task.from_dict(t)
        return None

    def delete(self, task_id: str) -> bool:
        with self._locked():
            tasks = self._read_raw()
            before = len(tasks)
            tasks = [t for t in tasks if t["id"] != task_id]
            if len(tasks) < before:
                self._write_raw(tasks)
                return True
        return False

    def list_all(self) -> list[Task]:
        with self._locked(fcntl.LOCK_SH):
            return [Task.from_dict(t) for t in self._read_raw()]

    def list_by_status(self, status: str) -> list[Task]:
        return [t for t in self.list_all() if t.status == status]

    def list_by_agent(self, agent: str) -> list[Task]:
        return [t for t in self.list_all() if t.agent == agent]

    # --- Scheduling ---

    def get_next_unblocked(self, agent: str | None = None) -> Task | None:
        """Return highest-priority pending task whose dependencies are all completed."""
        with self._locked(fcntl.LOCK_SH):
            tasks = [Task.from_dict(t) for t in self._read_raw()]

        completed_ids = {t.id for t in tasks if t.status == "completed"}
        candidates = []
        for t in tasks:
            if t.status != "pending":
                continue
            if agent and t.agent != agent:
                continue
            if t.depends_on and not all(d in completed_ids for d in t.depends_on):
                continue
            if t.attempts >= t.max_attempts:
                continue
            candidates.append(t)

        if not candidates:
            return None
        # Sort by priority desc, then created_at asc
        candidates.sort(key=lambda t: (-t.priority, t.created_at))
        return candidates[0]

    def requeue_interrupted(self) -> list[str]:
        """Reset in_progress tasks back to pending. Returns list of requeued IDs."""
        requeued = []
        with self._locked():
            tasks = self._read_raw()
            for t in tasks:
                if t["status"] == "in_progress":
                    t["status"] = "pending"
                    requeued.append(t["id"])
            if requeued:
                self._write_raw(tasks)
        return requeued

    # --- Dependency Validation ---

    def has_cycle(self, task_id: str, depends_on: list[str]) -> bool:
        """Check if adding depends_on to task_id would create a cycle (DFS)."""
        with self._locked(fcntl.LOCK_SH):
            tasks = {t["id"]: t for t in self._read_raw()}

        # Build adjacency: task -> tasks it depends on
        graph: dict[str, list[str]] = {}
        for tid, t in tasks.items():
            graph[tid] = list(t.get("depends_on", []))
        # Apply proposed change
        graph.setdefault(task_id, [])
        graph[task_id] = list(depends_on)

        # DFS cycle detection
        WHITE, GRAY, BLACK = 0, 1, 2
        color: dict[str, int] = {tid: WHITE for tid in graph}

        def dfs(node: str) -> bool:
            color[node] = GRAY
            for dep in graph.get(node, []):
                if dep not in color:
                    continue
                if color[dep] == GRAY:
                    return True
                if color[dep] == WHITE and dfs(dep):
                    return True
            color[node] = BLACK
            return False

        return dfs(task_id)

    def add_dependency(self, task_id: str, depends_on_id: str) -> bool:
        """Add a dependency, rejecting if it would create a cycle."""
        task = self.get(task_id)
        if not task:
            return False
        new_deps = list(set(task.depends_on + [depends_on_id]))
        if self.has_cycle(task_id, new_deps):
            return False
        self.update(task_id, depends_on=new_deps)
        return True

    # --- Bulk Operations ---

    def add_batch(self, tasks: list[Task]) -> list[Task]:
        """Add multiple tasks atomically."""
        with self._locked():
            existing = self._read_raw()
            existing_ids = {t["id"] for t in existing}
            for task in tasks:
                while task.id in existing_ids:
                    task.id = uuid.uuid4().hex[:8]
                existing_ids.add(task.id)
                existing.append(task.to_dict())
            self._write_raw(existing)
        return tasks

    def clear_completed(self) -> int:
        """Remove all completed tasks. Returns count removed."""
        with self._locked():
            tasks = self._read_raw()
            before = len(tasks)
            tasks = [t for t in tasks if t["status"] != "completed"]
            self._write_raw(tasks)
        return before - len(tasks)


class _FileLock:
    """Simple fcntl-based file lock context manager."""

    def __init__(self, path: Path, mode: int = fcntl.LOCK_EX):
        self.path = path
        self.mode = mode
        self._fd: int | None = None

    def __enter__(self) -> _FileLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR)
        fcntl.flock(self._fd, self.mode)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None
