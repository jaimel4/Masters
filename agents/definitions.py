"""Agent definitions — load config.yaml and prompt files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

CONFIG_PATH = Path(__file__).parent / "config.yaml"
PROMPTS_DIR = Path(__file__).parent / "prompts"


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load the full config.yaml."""
    cfg_path = path or CONFIG_PATH
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def get_agent_config(agent_name: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Get configuration for a specific agent.

    Args:
        agent_name: Agent name (e.g. "planner", "ml_engineer").
        config: Pre-loaded config dict, or None to load from disk.

    Returns:
        Agent config dict with model, max_turns, allowed_tools, etc.

    Raises:
        KeyError: If agent not found in config.
    """
    if config is None:
        config = load_config()
    agents = config.get("agents", {})
    if agent_name not in agents:
        raise KeyError(f"Agent '{agent_name}' not found. Available: {list(agents.keys())}")
    return agents[agent_name]


def load_prompt(agent_name: str) -> str:
    """Load the system prompt for an agent from its .md file.

    Args:
        agent_name: Agent name matching a file in agents/prompts/{name}.md

    Returns:
        Prompt text.

    Raises:
        FileNotFoundError: If prompt file doesn't exist.
    """
    prompt_path = PROMPTS_DIR / f"{agent_name}.md"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


def list_agents(config: dict[str, Any] | None = None) -> list[str]:
    """List all configured agent names."""
    if config is None:
        config = load_config()
    return list(config.get("agents", {}).keys())


def get_pipeline(pipeline_name: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Get a pipeline definition by name.

    Args:
        pipeline_name: Pipeline name (e.g. "chapter-update", "ml-integration").
        config: Pre-loaded config dict, or None to load from disk.

    Returns:
        Pipeline config dict with description and stages.

    Raises:
        KeyError: If pipeline not found.
    """
    if config is None:
        config = load_config()
    pipelines = config.get("pipelines", {})
    if pipeline_name not in pipelines:
        raise KeyError(f"Pipeline '{pipeline_name}' not found. Available: {list(pipelines.keys())}")
    return pipelines[pipeline_name]


def list_pipelines(config: dict[str, Any] | None = None) -> list[str]:
    """List all configured pipeline names."""
    if config is None:
        config = load_config()
    return list(config.get("pipelines", {}).keys())


def validate_config(config: dict[str, Any] | None = None) -> list[str]:
    """Validate config.yaml for common issues. Returns list of warnings."""
    if config is None:
        config = load_config()

    warnings = []
    agents = config.get("agents", {})

    for name, cfg in agents.items():
        if "model" not in cfg:
            warnings.append(f"Agent '{name}' missing 'model'")
        if "max_turns" not in cfg:
            warnings.append(f"Agent '{name}' missing 'max_turns'")
        if "allowed_tools" not in cfg:
            warnings.append(f"Agent '{name}' missing 'allowed_tools'")

        # Check prompt file exists
        prompt_path = PROMPTS_DIR / f"{name}.md"
        if not prompt_path.exists():
            warnings.append(f"Agent '{name}' missing prompt file: {prompt_path}")

    # Validate pipelines reference valid agents
    for pname, pcfg in config.get("pipelines", {}).items():
        for i, stage in enumerate(pcfg.get("stages", [])):
            if stage.get("agent") not in agents:
                warnings.append(
                    f"Pipeline '{pname}' stage {i} references unknown agent '{stage.get('agent')}'"
                )

    return warnings
