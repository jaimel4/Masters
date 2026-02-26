"""Agent runner — wraps ClaudeSDKClient with streaming, hooks, and checkpointing."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.checkpoints import (
    setup_sdk_checkpointing,
    snapshot_files,
    store_checkpoint_ids,
)
from agents.definitions import get_agent_config, load_config, load_prompt
from agents.safety import safety_hook
from agents.tools import create_thesis_tools_server


@dataclass
class AgentResult:
    """Result from an agent run."""

    text: str = ""
    cost_usd: float = 0.0
    checkpoint_ids: list[str] = field(default_factory=list)
    session_id: str | None = None
    task_id: str | None = None
    error: str | None = None


# Type alias for approval callback
ApprovalCallback = Callable[
    [str, dict[str, Any], Any],
    Coroutine[Any, Any, Any],
]


class AgentRunner:
    """Runs agents via ClaudeSDKClient with safety hooks and checkpointing."""

    def __init__(
        self,
        project_root: str | Path,
        approval_callback: ApprovalCallback,
        config: dict[str, Any] | None = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.approval_callback = approval_callback
        self.config = config or load_config()
        self._mcp_server: Any | None = None

    def _get_mcp_server(self) -> Any:
        """Lazily create and cache the thesis tools MCP server."""
        if self._mcp_server is None:
            self._mcp_server = create_thesis_tools_server()
        return self._mcp_server

    async def run_agent(
        self,
        name: str,
        prompt: str,
        task_id: str | None = None,
        resume_session: str | None = None,
        snapshot_paths: list[str] | None = None,
    ) -> AgentResult:
        """
        Run a named agent with the given prompt.

        Args:
            name: Agent name from config.yaml.
            prompt: The task prompt to send.
            task_id: Optional task ID for checkpoint tracking.
            resume_session: Optional session ID to resume from.
            snapshot_paths: Optional file paths to snapshot before running.

        Returns:
            AgentResult with text output, cost, checkpoint IDs, session ID.
        """
        try:
            from claude_agent_sdk import (
                AssistantMessage,
                ClaudeAgentOptions,
                ClaudeSDKClient,
                HookMatcher,
                ResultMessage,
                TextBlock,
                UserMessage,
            )
        except ImportError:
            return AgentResult(
                task_id=task_id,
                error="claude-agent-sdk not installed. Install with: pip install claude-agent-sdk",
            )

        cfg = get_agent_config(name, self.config)
        agent_prompt = load_prompt(name)

        # Enable SDK file checkpointing
        setup_sdk_checkpointing()

        # Create Bash backstop snapshot if needed
        if snapshot_paths and task_id:
            snapshot_files(task_id, snapshot_paths)

        # Keepalive hook (required for permission_mode="default")
        async def keepalive_hook(input_data, tool_use_id, context):
            return {"continue_": True}

        # Build MCP servers dict if any agent tools reference thesis_tools
        mcp_servers: dict[str, Any] = {}
        tools = cfg.get("allowed_tools", [])
        if any(t.startswith("mcp__thesis_tools__") for t in tools):
            mcp_servers["thesis_tools"] = self._get_mcp_server()

        options = ClaudeAgentOptions(
            model=cfg["model"],
            system_prompt={
                "type": "preset",
                "preset": "claude_code",
                "append": agent_prompt,
            },
            setting_sources=["project"],
            max_turns=cfg["max_turns"],
            allowed_tools=cfg["allowed_tools"],
            permission_mode=cfg.get("permission_mode", "default"),
            can_use_tool=self.approval_callback,
            cwd=str(self.project_root),
            mcp_servers=mcp_servers,
            hooks={
                "PreToolUse": [
                    HookMatcher(matcher=None, hooks=[keepalive_hook]),
                    HookMatcher(matcher=None, hooks=[safety_hook]),
                ],
            },
            enable_file_checkpointing=True,
            max_budget_usd=cfg.get("max_budget_usd", 1.0),
            resume=resume_session,
        )

        results: list[str] = []
        cost = 0.0
        checkpoints: list[str] = []
        session_id: str | None = None

        try:
            async with ClaudeSDKClient(options=options) as client:
                await client.query(prompt)

                async for msg in client.receive_response():
                    if isinstance(msg, AssistantMessage):
                        for block in msg.content:
                            if isinstance(block, TextBlock):
                                results.append(block.text)
                    if isinstance(msg, UserMessage) and hasattr(msg, "uuid") and msg.uuid:
                        checkpoints.append(msg.uuid)
                    if isinstance(msg, ResultMessage):
                        cost = getattr(msg, "total_cost_usd", 0.0)
                        session_id = getattr(msg, "session_id", None)

        except Exception as e:
            return AgentResult(
                text="\n".join(results),
                cost_usd=cost,
                checkpoint_ids=checkpoints,
                session_id=session_id,
                task_id=task_id,
                error=str(e),
            )

        # Persist checkpoint data
        if task_id:
            store_checkpoint_ids(task_id, checkpoints, session_id)

        return AgentResult(
            text="\n".join(results),
            cost_usd=cost,
            checkpoint_ids=checkpoints,
            session_id=session_id,
            task_id=task_id,
        )
