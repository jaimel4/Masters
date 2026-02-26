"""Tests for agents.orchestrator — CLI commands, approval, pipeline creation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from agents.definitions import get_agent_config, get_pipeline, load_config
from agents.orchestrator import app, terminal_approval
from agents.tasks import Task

runner = CliRunner()


# --- Config Validation ---


class TestAgentConfigs:
    """Verify each agent has correct config structure."""

    def test_all_agents_have_model(self):
        config = load_config()
        for name, cfg in config["agents"].items():
            assert "model" in cfg, f"Agent '{name}' missing 'model'"

    def test_all_agents_have_max_turns(self):
        config = load_config()
        for name, cfg in config["agents"].items():
            assert "max_turns" in cfg, f"Agent '{name}' missing 'max_turns'"

    def test_all_agents_have_allowed_tools(self):
        config = load_config()
        for name, cfg in config["agents"].items():
            assert "allowed_tools" in cfg, f"Agent '{name}' missing 'allowed_tools'"

    def test_planner_is_read_only(self):
        cfg = get_agent_config("planner")
        write_tools = {"Write", "Edit", "Bash"}
        agent_tools = set(cfg["allowed_tools"])
        assert not write_tools & agent_tools, "Planner should be read-only"

    def test_researcher_is_read_only(self):
        cfg = get_agent_config("researcher")
        write_tools = {"Write", "Edit", "Bash"}
        agent_tools = set(cfg["allowed_tools"])
        assert not write_tools & agent_tools, "Researcher should be read-only"

    def test_ml_engineer_has_bash(self):
        cfg = get_agent_config("ml_engineer")
        assert "Bash" in cfg["allowed_tools"]

    def test_code_quality_has_bash(self):
        cfg = get_agent_config("code_quality")
        assert "Bash" in cfg["allowed_tools"]

    def test_reviewer_is_read_only(self):
        cfg = get_agent_config("reviewer")
        write_tools = {"Write", "Edit", "Bash"}
        agent_tools = set(cfg["allowed_tools"])
        assert not write_tools & agent_tools, "Reviewer should be read-only"

    def test_ideas_agent_is_read_only(self):
        cfg = get_agent_config("ideas_agent")
        write_tools = {"Write", "Edit", "Bash"}
        agent_tools = set(cfg["allowed_tools"])
        assert not write_tools & agent_tools, "Ideas agent should be read-only"

    def test_all_agents_have_prompts(self):
        """Every agent in config should have a matching prompt file."""
        config = load_config()
        prompts_dir = Path(__file__).resolve().parent.parent.parent / "agents" / "prompts"
        for name in config["agents"]:
            prompt_file = prompts_dir / f"{name}.md"
            assert prompt_file.exists(), f"Missing prompt for agent '{name}': {prompt_file}"

    def test_thirteen_agents_configured(self):
        config = load_config()
        assert len(config["agents"]) == 13

    def test_webapp_developer_has_bash(self):
        cfg = get_agent_config("webapp_developer")
        assert "Bash" in cfg["allowed_tools"]
        assert "Write" in cfg["allowed_tools"]
        assert "Edit" in cfg["allowed_tools"]


# --- Pipeline Validation ---


class TestPipelineConfigs:
    def test_chapter_update_pipeline(self):
        pipe = get_pipeline("chapter-update")
        assert len(pipe["stages"]) == 5
        agents = [s["agent"] for s in pipe["stages"]]
        assert agents == [
            "writer",
            "de_ai_editor",
            "reference_auditor",
            "latex_converter",
            "reviewer",
        ]

    def test_ml_integration_pipeline_stroke_coverage(self):
        """ML-integration pipeline must cover ischemic, hemorrhagic, and combined."""
        pipe = get_pipeline("ml-integration")
        descriptions = [s["description_template"] for s in pipe["stages"]]
        desc_text = " ".join(descriptions).lower()
        assert "ischemic" in desc_text, "ML pipeline must cover ischemic stroke"
        assert "hemorrhagic" in desc_text, "ML pipeline must cover hemorrhagic stroke"
        assert (
            "combined" in desc_text or "all-strokes" in desc_text
        ), "ML pipeline must cover combined/all-strokes"

    def test_webapp_feature_pipeline(self):
        pipe = get_pipeline("webapp-feature")
        agents = [s["agent"] for s in pipe["stages"]]
        assert "ideas_agent" in agents, "webapp-feature should start with ideas"
        assert "webapp_developer" in agents, "webapp-feature must include webapp_developer"
        assert "writer" in agents, "webapp-feature should update thesis chapters"

    def test_webapp_improve_pipeline(self):
        pipe = get_pipeline("webapp-improve")
        agents = [s["agent"] for s in pipe["stages"]]
        assert agents[0] == "ideas_agent", "webapp-improve should start with ideas"
        assert "webapp_developer" in agents

    def test_pipeline_agents_exist(self):
        config = load_config()
        agents = set(config["agents"].keys())
        for pname, pcfg in config.get("pipelines", {}).items():
            for stage in pcfg["stages"]:
                assert (
                    stage["agent"] in agents
                ), f"Pipeline '{pname}' references unknown agent '{stage['agent']}'"


# --- CLI Commands ---


class TestStatusCommand:
    def test_empty_queue(self, tmp_path):
        with patch("agents.orchestrator.TaskQueue") as MockQueue:
            MockQueue.return_value.list_all.return_value = []
            result = runner.invoke(app, ["status"])
            assert result.exit_code == 0
            assert "empty" in result.output.lower()

    def test_with_tasks(self, tmp_path):
        with patch("agents.orchestrator.TaskQueue") as MockQueue:
            MockQueue.return_value.list_all.return_value = [
                Task(id="abc123", description="Test task", agent="planner", status="pending"),
            ]
            result = runner.invoke(app, ["status"])
            assert result.exit_code == 0
            assert "abc123" in result.output


class TestValidateCommand:
    def test_valid_config(self):
        result = runner.invoke(app, ["validate"])
        assert result.exit_code == 0
        assert "valid" in result.output.lower() or result.exit_code == 0

    def test_lists_agents(self):
        result = runner.invoke(app, ["list-agents"])
        assert result.exit_code == 0
        assert "planner" in result.output
        assert "ml_engineer" in result.output

    def test_lists_pipelines(self):
        result = runner.invoke(app, ["list-pipelines"])
        assert result.exit_code == 0
        assert "chapter-update" in result.output
        assert "ml-integration" in result.output


class TestPipelineCommand:
    def test_creates_tasks(self):
        with patch("agents.orchestrator.TaskQueue") as MockQueue:
            mock_queue = MockQueue.return_value
            mock_queue.add_batch.side_effect = lambda tasks: tasks
            mock_queue.add_dependency.return_value = True

            result = runner.invoke(app, ["pipeline", "chapter-update", "Chapter 4"])
            assert result.exit_code == 0
            assert "chapter-update" in result.output.lower() or "5 tasks" in result.output.lower()

    def test_unknown_pipeline(self):
        result = runner.invoke(app, ["pipeline", "nonexistent", "target"])
        assert result.exit_code == 1


class TestUsageCommand:
    def test_no_usage_data(self, tmp_path):
        with patch("agents.orchestrator.USAGE_LOG", tmp_path / "missing.jsonl"):
            result = runner.invoke(app, ["usage"])
            assert result.exit_code == 0
            assert "no usage" in result.output.lower()


# --- Terminal Approval ---


class TestTerminalApproval:
    def test_approve_yes(self):
        from claude_agent_sdk import PermissionResultAllow

        context = {}
        with patch("builtins.input", return_value="y"):
            result = asyncio.run(terminal_approval("Read", {"file_path": "test.py"}, context))
            assert isinstance(result, PermissionResultAllow)

    def test_approve_always(self):
        context = {}
        with patch("builtins.input", return_value="always"):
            asyncio.run(terminal_approval("Read", {"file_path": "test.py"}, context))
            assert context.get("auto_approve") is True

    def test_deny(self):
        from claude_agent_sdk import PermissionResultDeny

        context = {}
        with patch("builtins.input", return_value="n"):
            result = asyncio.run(terminal_approval("Read", {"file_path": "test.py"}, context))
            assert isinstance(result, PermissionResultDeny)
            assert result.message == "User denied"

    def test_auto_approve_after_always(self):
        from claude_agent_sdk import PermissionResultAllow

        context = {"auto_approve": True}
        result = asyncio.run(terminal_approval("Read", {"file_path": "test.py"}, context))
        assert isinstance(result, PermissionResultAllow)


# --- MCP Server Integration ---


class TestMcpServerIntegration:
    """Verify MCP tools are wired into AgentRunner."""

    def test_runner_creates_mcp_server_for_agents_with_mcp_tools(self):
        """Agents with mcp__thesis_tools__ in allowed_tools get the MCP server."""
        from agents.runner import AgentRunner

        runner = AgentRunner(
            project_root="/tmp",
            approval_callback=terminal_approval,
        )
        server = runner._get_mcp_server()
        assert server is not None
        assert server["type"] == "sdk"
        assert server["name"] == "thesis_tools"

    def test_mcp_server_is_cached(self):
        """The MCP server should be created once and reused."""
        from agents.runner import AgentRunner

        runner = AgentRunner(
            project_root="/tmp",
            approval_callback=terminal_approval,
        )
        server1 = runner._get_mcp_server()
        server2 = runner._get_mcp_server()
        assert server1 is server2

    def test_all_agents_with_mcp_tools_listed(self):
        """Every agent with mcp__ tools references a valid tool name."""
        config = load_config()
        valid_mcp_tools = {
            "mcp__thesis_tools__kaggle_status",
            "mcp__thesis_tools__run_tests",
            "mcp__thesis_tools__run_lint",
            "mcp__thesis_tools__bib_lookup",
            "mcp__thesis_tools__task_queue_op",
        }
        for name, cfg in config["agents"].items():
            for tool in cfg.get("allowed_tools", []):
                if tool.startswith("mcp__"):
                    assert (
                        tool in valid_mcp_tools
                    ), f"Agent '{name}' references unknown MCP tool '{tool}'"
