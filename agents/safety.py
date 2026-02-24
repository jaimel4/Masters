"""Safety hooks for agent tool use — path restrictions, bash blocking, rate limits."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any

# --- Configuration ---

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BLOCKED_PATHS = [".env", ".git/", "*credential*", "*secret*", "*.pem", "*.key"]

ALLOWED_READ_DIRS = [
    "agents/",
    "docs/",
    "thesis/",
    "experiments/",
    "src/",
    "tests/",
    "configs/",
]

ALLOWED_WRITE_DIRS = [
    "agents/",
    "docs/",
    "thesis/",
    "experiments/",
    "src/",
    "tests/",
]

ALLOWED_ROOT_FILES = [
    "pyproject.toml",
    ".gitignore",
    "CLAUDE.md",
    "PROGRESS.md",
]

BLOCKED_BASH = [
    "rm -rf",
    "rm  -r",
    "rm -r -f",
    "git push --force",
    "git push -f",
    "git reset --hard",
    "git clean",
    "git checkout .",
    "git restore .",
]


# --- Path Helpers ---


def _resolve_path(path_str: str) -> Path:
    """Resolve a path, handling relative paths against project root."""
    p = Path(path_str)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.resolve()


def _is_within_project(path: Path) -> bool:
    """Check if resolved path is within the project root."""
    try:
        path.relative_to(PROJECT_ROOT)
        return True
    except ValueError:
        return False


def _matches_blocked(path: Path) -> bool:
    """Check if path matches any blocked pattern."""
    rel = str(path.relative_to(PROJECT_ROOT)) if _is_within_project(path) else str(path)
    for pattern in BLOCKED_PATHS:
        if fnmatch.fnmatch(rel, pattern):
            return True
        if fnmatch.fnmatch(path.name, pattern):
            return True
        # Check if any path component matches
        for part in path.parts:
            if fnmatch.fnmatch(part, pattern):
                return True
        # Check directory prefix patterns (e.g. ".git/" matches ".git/config")
        if pattern.endswith("/"):
            dir_name = pattern.rstrip("/")
            if dir_name in path.parts or rel.startswith(dir_name + "/"):
                return True
    return False


def _in_allowed_read_dir(path: Path) -> bool:
    """Check if path is within an allowed read directory."""
    if not _is_within_project(path):
        return False
    rel = str(path.relative_to(PROJECT_ROOT))
    for allowed in ALLOWED_READ_DIRS:
        if rel.startswith(allowed) or rel == allowed.rstrip("/"):
            return True
    return False


def _in_allowed_write_dir(path: Path) -> bool:
    """Check if path is within an allowed write directory."""
    if not _is_within_project(path):
        return False
    rel = str(path.relative_to(PROJECT_ROOT))
    for allowed in ALLOWED_WRITE_DIRS:
        if rel.startswith(allowed) or rel == allowed.rstrip("/"):
            return True
    return False


def _is_allowed_root_file(path: Path) -> bool:
    """Check if path is an allowed root-level file."""
    if not _is_within_project(path):
        return False
    rel = str(path.relative_to(PROJECT_ROOT))
    return rel in ALLOWED_ROOT_FILES


def _get_path(tool: str, inp: dict[str, Any]) -> Path | None:
    """Extract the path argument from a tool input."""
    if tool == "Read":
        raw = inp.get("file_path")
    elif tool == "Glob" or tool == "Grep":
        raw = inp.get("path")
    elif tool in ("Write", "Edit"):
        raw = inp.get("file_path")
    else:
        return None
    if not raw:
        return None
    return _resolve_path(raw)


def _bash_writes_file(cmd: str) -> bool:
    """Detect if a bash command writes to a file (should use Write/Edit instead)."""
    write_patterns = [
        r">\s",  # redirect
        r">>\s",  # append redirect
        r"\bcat\b.*<<",  # heredoc
        r"\becho\b.*>",  # echo redirect
        r"\bprintf\b.*>",  # printf redirect
        r"\btee\b",  # tee
    ]
    return any(re.search(pattern, cmd) for pattern in write_patterns)


def _deny(reason: str) -> dict[str, Any]:
    """Return a deny result."""
    return {"type": "deny", "reason": reason}


# --- Main Safety Hook ---


async def safety_hook(
    input_data: dict[str, Any],
    tool_use_id: str,
    context: dict[str, Any],
) -> dict[str, Any]:
    """
    PreToolUse safety hook.

    Returns {"continue_": True} to allow, or {"type": "deny", "reason": ...} to block.
    """
    tool = input_data.get("tool_name", "")
    inp = input_data.get("tool_input", {})

    # --- Read/Glob/Grep path restriction ---
    if tool in ("Read", "Glob", "Grep"):
        path = _get_path(tool, inp)
        if path:
            if not _is_within_project(path):
                return _deny(f"Read outside project: {path}")
            if _matches_blocked(path):
                return _deny(f"Blocked read path: {path}")

    # --- Write/Edit path restriction ---
    if tool in ("Write", "Edit"):
        path = _get_path(tool, inp)
        if path:
            if not _is_within_project(path):
                return _deny(f"Path outside project root: {path}")
            if _matches_blocked(path):
                return _deny(f"Blocked path: {path}")
            if not _in_allowed_write_dir(path) and not _is_allowed_root_file(path):
                return _deny(f"Write not allowed: {path}")

    # --- Bash restriction ---
    if tool == "Bash":
        cmd = inp.get("command", "")
        for pattern in BLOCKED_BASH:
            if pattern in cmd:
                return _deny(f"Blocked command: {pattern}")
        if _bash_writes_file(cmd):
            return _deny("Use Write/Edit instead of Bash for file operations")

    # --- WebFetch rate limit ---
    if tool == "WebFetch":
        context.setdefault("webfetch_count", 0)
        context["webfetch_count"] += 1
        if context["webfetch_count"] > 20:
            return _deny("WebFetch rate limit exceeded (20/session)")

    # Allow by default (required for permission_mode="default")
    return {"continue_": True}
