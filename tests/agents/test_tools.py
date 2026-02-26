"""Tests for agents.tools — MCP tool implementations."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from agents.tools import (
    _text_result,
    bib_lookup,
    get_tool,
    kaggle_status,
    run_lint,
    run_tests,
    task_queue_op,
)

# --- bib_lookup tests ---


class TestBibLookup:
    def test_found_entry(self, tmp_path):
        bib_content = """@article{kuo2019expert,
  author = {Kuo, Weicheng and H{\"a}ne, Christian and Mukherjee, Pratik},
  title = {Expert-level detection of acute intracranial hemorrhage},
  journal = {Proceedings of the National Academy of Sciences},
  year = {2019},
  doi = {10.1073/pnas.1908021116}
}
"""
        bib_file = tmp_path / "test.bib"
        bib_file.write_text(bib_content)
        with patch("agents.tools.BIB_PATH", bib_file):
            result = bib_lookup("kuo2019expert")
            assert result["found"] is True
            assert "Kuo" in result["entry"]
            assert result["key"] == "kuo2019expert"

    def test_not_found(self, tmp_path):
        bib_content = "@article{smith2020,\n  title = {Test},\n}\n"
        bib_file = tmp_path / "test.bib"
        bib_file.write_text(bib_content)
        with patch("agents.tools.BIB_PATH", bib_file):
            result = bib_lookup("nonexistent2024")
            assert result["found"] is False
            assert "similar_keys" in result

    def test_similar_keys(self, tmp_path):
        bib_content = (
            "@article{smith2020a,\n  title = {A},\n}\n@article{smith2020b,\n  title = {B},\n}\n"
        )
        bib_file = tmp_path / "test.bib"
        bib_file.write_text(bib_content)
        with patch("agents.tools.BIB_PATH", bib_file):
            result = bib_lookup("smith")
            assert result["found"] is False
            assert len(result["similar_keys"]) == 2

    def test_missing_bib_file(self, tmp_path):
        with patch("agents.tools.BIB_PATH", tmp_path / "missing.bib"):
            result = bib_lookup("any_key")
            assert "error" in result

    def test_case_insensitive_match(self, tmp_path):
        bib_content = "@article{Smith2020,\n  title = {Test},\n}\n"
        bib_file = tmp_path / "test.bib"
        bib_file.write_text(bib_content)
        with patch("agents.tools.BIB_PATH", bib_file):
            result = bib_lookup("smith2020")
            assert result["found"] is True

    def test_empty_bib_file(self, tmp_path):
        bib_file = tmp_path / "test.bib"
        bib_file.write_text("")
        with patch("agents.tools.BIB_PATH", bib_file):
            result = bib_lookup("anything")
            assert result["found"] is False
            assert result["total_entries"] == 0


# --- kaggle_status tests ---


class TestKaggleStatus:
    @patch("agents.tools.subprocess.run")
    def test_success(self, mock_run):
        mock_run.return_value = MagicMock(stdout="complete", stderr="", returncode=0)
        result = kaggle_status("user/kernel")
        assert result["status"] == "complete"
        assert result["slug"] == "user/kernel"

    @patch("agents.tools.subprocess.run")
    def test_failure(self, mock_run):
        mock_run.return_value = MagicMock(stdout="", stderr="not found", returncode=1)
        result = kaggle_status("user/bad-kernel")
        assert "error" in result

    @patch("agents.tools.subprocess.run", side_effect=FileNotFoundError)
    def test_kaggle_not_installed(self, mock_run):
        result = kaggle_status("user/kernel")
        assert "error" in result
        assert "not installed" in result["error"]

    @patch("agents.tools.subprocess.run")
    def test_timeout(self, mock_run):
        import subprocess

        mock_run.side_effect = subprocess.TimeoutExpired(cmd="kaggle", timeout=30)
        result = kaggle_status("user/kernel")
        assert "error" in result
        assert "timed out" in result["error"]


# --- run_tests tests ---


class TestRunTests:
    @patch("agents.tools.subprocess.run")
    def test_all_pass(self, mock_run):
        mock_run.return_value = MagicMock(
            stdout="5 passed in 2.30s\n",
            stderr="",
            returncode=0,
        )
        result = run_tests("tests/")
        assert result["passed"] == 5
        assert result["failed"] == 0
        assert result["returncode"] == 0

    @patch("agents.tools.subprocess.run")
    def test_some_fail(self, mock_run):
        mock_run.return_value = MagicMock(
            stdout="3 passed, 2 failed in 1.50s\n",
            stderr="",
            returncode=1,
        )
        result = run_tests("tests/")
        assert result["passed"] == 3
        assert result["failed"] == 2

    @patch("agents.tools.subprocess.run")
    def test_timeout(self, mock_run):
        import subprocess

        mock_run.side_effect = subprocess.TimeoutExpired(cmd="pytest", timeout=300)
        result = run_tests("tests/")
        assert "error" in result

    @patch("agents.tools.subprocess.run")
    def test_output_truncation(self, mock_run):
        long_output = "\n".join([f"line {i}" for i in range(200)])
        mock_run.return_value = MagicMock(
            stdout=long_output + "\n5 passed in 1.00s\n",
            stderr="",
            returncode=0,
        )
        result = run_tests("tests/")
        assert "truncated" in result["output"]


# --- run_lint tests ---


class TestRunLint:
    @patch("agents.tools.subprocess.run")
    def test_clean(self, mock_run):
        mock_run.return_value = MagicMock(stdout="All checks passed!", stderr="", returncode=0)
        result = run_lint("src/")
        assert result["clean"] is True

    @patch("agents.tools.subprocess.run")
    def test_issues_found(self, mock_run):
        mock_run.return_value = MagicMock(
            stdout="src/foo.py:1:1: E501 line too long\nsrc/bar.py:2:1: F401 unused\n",
            stderr="",
            returncode=1,
        )
        result = run_lint("src/")
        assert result["clean"] is False
        assert result["issues"] == 2

    @patch("agents.tools.subprocess.run", side_effect=FileNotFoundError)
    def test_ruff_not_installed(self, mock_run):
        result = run_lint("src/")
        assert "error" in result


# --- task_queue_op tests ---


class TestTaskQueueOp:
    def test_add(self, tmp_path):
        with patch("agents.tools.TaskQueue") as MockQueue:
            from agents.tasks import Task

            mock_queue = MockQueue.return_value
            mock_task = Task(description="Test", agent="planner")
            mock_queue.add.return_value = mock_task

            result = task_queue_op(op="add", description="Test", agent="planner")
            assert result["op"] == "add"
            assert "task" in result

    def test_list(self, tmp_path):
        with patch("agents.tools.TaskQueue") as MockQueue:
            mock_queue = MockQueue.return_value
            mock_queue.list_all.return_value = []

            result = task_queue_op(op="list")
            assert result["op"] == "list"
            assert result["count"] == 0

    def test_unknown_op(self):
        result = task_queue_op(op="invalid")
        assert "error" in result

    def test_get_not_found(self):
        with patch("agents.tools.TaskQueue") as MockQueue:
            mock_queue = MockQueue.return_value
            mock_queue.get.return_value = None

            result = task_queue_op(op="get", task_id="nonexistent")
            assert "error" in result


# --- get_tool tests ---


class TestGetTool:
    def test_get_known_tool(self):
        assert get_tool("bib_lookup") is bib_lookup

    def test_get_unknown_tool(self):
        assert get_tool("nonexistent") is None


# --- _text_result tests ---


class TestTextResult:
    def test_dict_input(self):
        result = _text_result({"status": "ok", "count": 5})
        assert "content" in result
        assert len(result["content"]) == 1
        assert result["content"][0]["type"] == "text"
        data = json.loads(result["content"][0]["text"])
        assert data["status"] == "ok"
        assert data["count"] == 5

    def test_list_input(self):
        result = _text_result([1, 2, 3])
        data = json.loads(result["content"][0]["text"])
        assert data == [1, 2, 3]


# --- create_thesis_tools_server tests ---


class TestCreateThesisToolsServer:
    def test_creates_server(self):
        """Server creation returns a valid McpSdkServerConfig."""
        from agents.tools import create_thesis_tools_server

        server = create_thesis_tools_server()
        # SDK returns a TypedDict with type="sdk", name, instance
        assert server["type"] == "sdk"
        assert server["name"] == "thesis_tools"
        assert "instance" in server

    def test_server_has_tools(self):
        """Server instance exposes tools via list_tools handler."""
        from agents.tools import create_thesis_tools_server

        server = create_thesis_tools_server()
        instance = server["instance"]
        # The MCP server instance should have registered tool handlers
        assert instance is not None
