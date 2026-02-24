"""MCP tools for the thesis agent orchestrator."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from agents.tasks import Task, TaskQueue

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BIB_PATH = PROJECT_ROOT / "thesis" / "references.bib"


# --- Tool Implementations ---


def kaggle_status(slug: str) -> dict[str, Any]:
    """Check Kaggle kernel status via CLI.

    Args:
        slug: Kaggle kernel slug (e.g. "jaimekruger/rsna-ich-classical-ml-vs-deep-learning")

    Returns:
        dict with status, or error message.
    """
    try:
        result = subprocess.run(
            ["kaggle", "kernels", "status", slug],
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = result.stdout.strip()
        if result.returncode != 0:
            return {
                "error": result.stderr.strip() or "kaggle command failed",
                "returncode": result.returncode,
            }
        return {"status": output, "slug": slug}
    except FileNotFoundError:
        return {"error": "kaggle CLI not installed"}
    except subprocess.TimeoutExpired:
        return {"error": "kaggle command timed out"}


def run_tests(path: str = "tests/", markers: str = "") -> dict[str, Any]:
    """Run pytest on the given path and return parsed results.

    Args:
        path: Test path relative to project root.
        markers: Optional pytest markers (e.g. "-m 'not slow'").

    Returns:
        dict with passed, failed, errors, output summary.
    """
    cmd = [sys.executable, "-m", "pytest", str(PROJECT_ROOT / path), "-v", "--tb=short"]
    if markers:
        cmd.extend(markers.split())

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(PROJECT_ROOT),
        )
    except subprocess.TimeoutExpired:
        return {"error": "pytest timed out after 300s"}

    output = result.stdout + result.stderr

    # Parse summary line like "5 passed, 2 failed, 1 error in 3.45s"
    # Extract individual counts separately for reliability
    passed_m = re.search(r"(\d+)\s+passed", output)
    failed_m = re.search(r"(\d+)\s+failed", output)
    error_m = re.search(r"(\d+)\s+error", output)
    duration_m = re.search(r"in\s+([\d.]+)s", output)
    parsed = {
        "passed": int(passed_m.group(1)) if passed_m else 0,
        "failed": int(failed_m.group(1)) if failed_m else 0,
        "errors": int(error_m.group(1)) if error_m else 0,
        "duration_s": float(duration_m.group(1)) if duration_m else 0.0,
        "returncode": result.returncode,
    }

    # Truncate output for display
    max_lines = 100
    lines = output.strip().split("\n")
    if len(lines) > max_lines:
        parsed["output"] = "\n".join(lines[:50] + ["... truncated ..."] + lines[-50:])
    else:
        parsed["output"] = output.strip()

    return parsed


def run_lint(path: str = "src/") -> dict[str, Any]:
    """Run ruff check on the given path.

    Args:
        path: Path relative to project root.

    Returns:
        dict with issue count and output.
    """
    try:
        result = subprocess.run(
            ["ruff", "check", str(PROJECT_ROOT / path)],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=str(PROJECT_ROOT),
        )
    except FileNotFoundError:
        return {"error": "ruff not installed"}
    except subprocess.TimeoutExpired:
        return {"error": "ruff timed out"}

    output = result.stdout.strip()
    # Count issues
    issues = len([line for line in output.split("\n") if line.strip() and ":" in line])
    return {
        "issues": issues,
        "clean": result.returncode == 0,
        "output": output[:5000],
    }


def bib_lookup(key: str) -> dict[str, Any]:
    """Look up a BibTeX entry by citation key.

    Args:
        key: Citation key (e.g. "kuo2019expert").

    Returns:
        dict with the entry text, or error if not found.
    """
    if not BIB_PATH.exists():
        return {"error": f"BibTeX file not found: {BIB_PATH}"}

    content = BIB_PATH.read_text(encoding="utf-8")

    # Find entry by key — handles @type{key, ... }
    pattern = rf"(@\w+\{{{re.escape(key)}\s*,.*?\n\}})"
    match = re.search(pattern, content, re.DOTALL)
    if match:
        return {"key": key, "entry": match.group(1).strip(), "found": True}

    # Try case-insensitive
    match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
    if match:
        return {"key": key, "entry": match.group(1).strip(), "found": True}

    # List near-matches
    all_keys = re.findall(r"@\w+\{(\w+)\s*,", content)
    similar = [k for k in all_keys if key.lower() in k.lower() or k.lower() in key.lower()]
    return {
        "key": key,
        "found": False,
        "similar_keys": similar[:10],
        "total_entries": len(all_keys),
    }


def task_queue_op(
    op: str,
    task_id: str = "",
    description: str = "",
    agent: str = "",
    depends_on: list[str] | None = None,
    priority: int = 0,
    task_type: str = "generic",
    status: str = "",
    result: str = "",
) -> dict[str, Any]:
    """CRUD operations on the task queue.

    Args:
        op: Operation — "add", "get", "update", "delete", "list", "next".
        task_id: Task ID (required for get/update/delete).
        description: Task description (for add).
        agent: Agent name (for add/next).
        depends_on: Dependency task IDs (for add).
        priority: Task priority (for add).
        task_type: Task type (for add).
        status: New status (for update).
        result: Task result text (for update).

    Returns:
        dict with operation result.
    """
    queue = TaskQueue()

    if op == "add":
        task = Task(
            description=description,
            agent=agent,
            depends_on=depends_on or [],
            priority=priority,
            task_type=task_type,
        )
        added = queue.add(task)
        return {"op": "add", "task": added.to_dict()}

    if op == "get":
        task = queue.get(task_id)
        if task:
            return {"op": "get", "task": task.to_dict()}
        return {"op": "get", "error": f"Task {task_id} not found"}

    if op == "update":
        kwargs: dict[str, Any] = {}
        if status:
            kwargs["status"] = status
        if result:
            kwargs["result"] = result
        updated = queue.update(task_id, **kwargs)
        if updated:
            return {"op": "update", "task": updated.to_dict()}
        return {"op": "update", "error": f"Task {task_id} not found"}

    if op == "delete":
        ok = queue.delete(task_id)
        return {"op": "delete", "deleted": ok, "task_id": task_id}

    if op == "list":
        tasks = queue.list_all()
        return {
            "op": "list",
            "count": len(tasks),
            "tasks": [t.to_dict() for t in tasks],
        }

    if op == "next":
        task = queue.get_next_unblocked(agent or None)
        if task:
            return {"op": "next", "task": task.to_dict()}
        return {"op": "next", "task": None, "message": "No unblocked tasks available"}

    return {"error": f"Unknown operation: {op}"}


# --- Tool Registry ---

TOOLS: dict[str, dict[str, Any]] = {
    "kaggle_status": {
        "function": kaggle_status,
        "description": "Check Kaggle kernel status",
        "parameters": {"slug": "str"},
    },
    "run_tests": {
        "function": run_tests,
        "description": "Run pytest on a path",
        "parameters": {"path": "str", "markers": "str"},
    },
    "run_lint": {
        "function": run_lint,
        "description": "Run ruff lint check",
        "parameters": {"path": "str"},
    },
    "bib_lookup": {
        "function": bib_lookup,
        "description": "Look up a BibTeX entry by citation key",
        "parameters": {"key": "str"},
    },
    "task_queue_op": {
        "function": task_queue_op,
        "description": "CRUD operations on the task queue",
        "parameters": {
            "op": "str",
            "task_id": "str",
            "description": "str",
            "agent": "str",
            "depends_on": "list[str]",
            "priority": "int",
            "task_type": "str",
            "status": "str",
            "result": "str",
        },
    },
}


def get_tool(name: str) -> Any:
    """Get a tool function by name."""
    entry = TOOLS.get(name)
    if entry:
        return entry["function"]
    return None
