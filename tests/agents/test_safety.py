"""Tests for agents.safety — path restrictions, bash blocking, rate limits."""

from __future__ import annotations

import asyncio
from pathlib import Path

from agents.safety import (
    PROJECT_ROOT,
    _bash_writes_file,
    _get_path,
    _in_allowed_read_dir,
    _in_allowed_write_dir,
    _is_allowed_root_file,
    _is_within_project,
    _matches_blocked,
    _resolve_path,
    safety_hook,
)

# --- Path Helper Tests ---


class TestPathHelpers:
    def test_resolve_relative_path(self):
        p = _resolve_path("src/foo.py")
        assert p.is_absolute()
        assert str(p).endswith("src/foo.py")

    def test_resolve_absolute_path(self):
        p = _resolve_path("/tmp/foo.py")
        # On macOS /tmp -> /private/tmp, so just check it's absolute and contains tmp
        assert p.is_absolute()
        assert "tmp" in str(p)
        assert str(p).endswith("foo.py")

    def test_is_within_project(self):
        assert _is_within_project(PROJECT_ROOT / "src" / "test.py")
        assert not _is_within_project(Path("/tmp/outside.py").resolve())

    def test_matches_blocked_env(self):
        assert _matches_blocked(PROJECT_ROOT / ".env")

    def test_matches_blocked_git(self):
        assert _matches_blocked(PROJECT_ROOT / ".git" / "config")

    def test_matches_blocked_credential(self):
        assert _matches_blocked(PROJECT_ROOT / "credentials.json")

    def test_matches_blocked_secret(self):
        assert _matches_blocked(PROJECT_ROOT / "secret_key.txt")

    def test_does_not_block_normal_file(self):
        assert not _matches_blocked(PROJECT_ROOT / "src" / "main.py")

    def test_in_allowed_read_dir(self):
        assert _in_allowed_read_dir(PROJECT_ROOT / "src" / "test.py")
        assert _in_allowed_read_dir(PROJECT_ROOT / "docs" / "chapter.md")
        assert _in_allowed_read_dir(PROJECT_ROOT / "tests" / "test_foo.py")
        assert not _in_allowed_read_dir(Path("/tmp/outside.py").resolve())

    def test_in_allowed_write_dir(self):
        assert _in_allowed_write_dir(PROJECT_ROOT / "src" / "test.py")
        assert _in_allowed_write_dir(PROJECT_ROOT / "agents" / "foo.py")
        assert not _in_allowed_write_dir(Path("/tmp/outside.py").resolve())

    def test_is_allowed_root_file(self):
        assert _is_allowed_root_file(PROJECT_ROOT / "pyproject.toml")
        assert _is_allowed_root_file(PROJECT_ROOT / "CLAUDE.md")
        assert not _is_allowed_root_file(PROJECT_ROOT / "random_file.txt")

    def test_get_path_read(self):
        p = _get_path("Read", {"file_path": "src/main.py"})
        assert p is not None
        assert str(p).endswith("src/main.py")

    def test_get_path_glob(self):
        p = _get_path("Glob", {"path": "src/"})
        assert p is not None

    def test_get_path_grep(self):
        p = _get_path("Grep", {"path": "tests/"})
        assert p is not None

    def test_get_path_write(self):
        p = _get_path("Write", {"file_path": "src/new.py"})
        assert p is not None

    def test_get_path_none_for_empty(self):
        assert _get_path("Read", {}) is None
        assert _get_path("Unknown", {"file_path": "test"}) is None


# --- Bash Write Detection ---


class TestBashWriteDetection:
    def test_redirect(self):
        assert _bash_writes_file("echo 'hello' > file.txt")

    def test_append(self):
        assert _bash_writes_file("echo 'hello' >> file.txt")

    def test_heredoc(self):
        assert _bash_writes_file("cat <<EOF > file.txt")

    def test_tee(self):
        assert _bash_writes_file("echo 'hello' | tee file.txt")

    def test_normal_command(self):
        assert not _bash_writes_file("pytest tests/ -v")

    def test_git_status(self):
        assert not _bash_writes_file("git status")


# --- Safety Hook Tests ---


def _run_hook(input_data, context=None):
    """Helper to run async safety_hook synchronously."""
    if context is None:
        context = {}
    return asyncio.run(safety_hook(input_data, "test-tool-id", context))


class TestSafetyHookRead:
    def test_read_within_project_allowed(self):
        result = _run_hook(
            {
                "tool_name": "Read",
                "tool_input": {"file_path": str(PROJECT_ROOT / "src" / "main.py")},
            }
        )
        assert result.get("continue_") is True

    def test_read_outside_project_denied(self):
        result = _run_hook(
            {
                "tool_name": "Read",
                "tool_input": {"file_path": "/etc/passwd"},
            }
        )
        assert result.get("type") == "deny"

    def test_read_blocked_path_denied(self):
        result = _run_hook(
            {
                "tool_name": "Read",
                "tool_input": {"file_path": str(PROJECT_ROOT / ".env")},
            }
        )
        assert result.get("type") == "deny"

    def test_glob_outside_project_denied(self):
        result = _run_hook(
            {
                "tool_name": "Glob",
                "tool_input": {"path": "/etc/"},
            }
        )
        assert result.get("type") == "deny"

    def test_grep_blocked_path_denied(self):
        result = _run_hook(
            {
                "tool_name": "Grep",
                "tool_input": {"path": str(PROJECT_ROOT / ".git" / "config")},
            }
        )
        assert result.get("type") == "deny"


class TestSafetyHookWrite:
    def test_write_in_allowed_dir(self):
        result = _run_hook(
            {
                "tool_name": "Write",
                "tool_input": {"file_path": str(PROJECT_ROOT / "src" / "new_file.py")},
            }
        )
        assert result.get("continue_") is True

    def test_write_outside_project_denied(self):
        result = _run_hook(
            {
                "tool_name": "Write",
                "tool_input": {"file_path": "/tmp/evil.py"},
            }
        )
        assert result.get("type") == "deny"

    def test_write_blocked_path_denied(self):
        result = _run_hook(
            {
                "tool_name": "Write",
                "tool_input": {"file_path": str(PROJECT_ROOT / ".env")},
            }
        )
        assert result.get("type") == "deny"

    def test_write_disallowed_dir_denied(self):
        result = _run_hook(
            {
                "tool_name": "Write",
                "tool_input": {"file_path": str(PROJECT_ROOT / "random_dir" / "file.py")},
            }
        )
        assert result.get("type") == "deny"

    def test_write_allowed_root_file(self):
        result = _run_hook(
            {
                "tool_name": "Write",
                "tool_input": {"file_path": str(PROJECT_ROOT / "pyproject.toml")},
            }
        )
        assert result.get("continue_") is True

    def test_edit_in_allowed_dir(self):
        result = _run_hook(
            {
                "tool_name": "Edit",
                "tool_input": {"file_path": str(PROJECT_ROOT / "agents" / "tasks.py")},
            }
        )
        assert result.get("continue_") is True


class TestSafetyHookBash:
    def test_normal_command_allowed(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "pytest tests/ -v"},
            }
        )
        assert result.get("continue_") is True

    def test_rm_rf_blocked(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "rm -rf /"},
            }
        )
        assert result.get("type") == "deny"

    def test_rm_r_with_spaces_blocked(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "rm  -r somedir"},
            }
        )
        assert result.get("type") == "deny"

    def test_rm_r_f_blocked(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "rm -r -f /important"},
            }
        )
        assert result.get("type") == "deny"

    def test_force_push_blocked(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git push --force origin main"},
            }
        )
        assert result.get("type") == "deny"

    def test_force_push_short_blocked(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git push -f origin main"},
            }
        )
        assert result.get("type") == "deny"

    def test_hard_reset_blocked(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git reset --hard HEAD~1"},
            }
        )
        assert result.get("type") == "deny"

    def test_git_clean_blocked(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git clean -fd"},
            }
        )
        assert result.get("type") == "deny"

    def test_git_checkout_dot_blocked(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git checkout ."},
            }
        )
        assert result.get("type") == "deny"

    def test_git_restore_dot_blocked(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git restore ."},
            }
        )
        assert result.get("type") == "deny"

    def test_bash_file_write_blocked(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "echo 'data' > output.txt"},
            }
        )
        assert result.get("type") == "deny"

    def test_git_status_allowed(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git status"},
            }
        )
        assert result.get("continue_") is True

    def test_python_command_allowed(self):
        result = _run_hook(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "python -m pytest tests/"},
            }
        )
        assert result.get("continue_") is True


class TestSafetyHookWebFetch:
    def test_webfetch_under_limit(self):
        context = {}
        for _i in range(20):
            result = _run_hook(
                {"tool_name": "WebFetch", "tool_input": {"url": "https://example.com"}},
                context,
            )
            assert result.get("continue_") is True

    def test_webfetch_over_limit(self):
        context = {"webfetch_count": 20}
        result = _run_hook(
            {"tool_name": "WebFetch", "tool_input": {"url": "https://example.com"}},
            context,
        )
        assert result.get("type") == "deny"
        assert "rate limit" in result.get("reason", "").lower()


class TestSafetyHookSymlink:
    def test_symlink_traversal_denied(self, tmp_path):
        """Symlinks that resolve outside project root should be denied."""
        link = tmp_path / "evil_link"
        link.symlink_to("/etc/passwd")
        result = _run_hook(
            {
                "tool_name": "Read",
                "tool_input": {"file_path": str(link)},
            }
        )
        assert result.get("type") == "deny"
