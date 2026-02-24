"""Orchestrator CLI — Typer-based interface for the multi-agent thesis system."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer

from agents.checkpoints import rewind_task
from agents.definitions import (
    get_agent_config,
    get_pipeline,
    list_agents,
    list_pipelines,
    load_config,
    validate_config,
)
from agents.tasks import Task, TaskQueue

PROJECT_ROOT = Path(__file__).resolve().parent.parent
USAGE_LOG = Path(__file__).parent / "usage_log.jsonl"

app = typer.Typer(
    name="agents",
    help="Multi-agent thesis orchestrator",
    no_args_is_help=True,
)


# --- Approval Callback ---


async def terminal_approval(
    tool_name: str,
    input_data: dict[str, Any],
    context: dict[str, Any],
) -> Any:
    """Interactive terminal approval for agent tool use."""
    # Auto-approve if previously set
    if context.get("auto_approve"):
        try:
            from claude_agent_sdk import PermissionResultAllow

            return PermissionResultAllow()
        except ImportError:
            return {"continue_": True}

    display = json.dumps(input_data, indent=2, default=str)
    if len(display) > 500:
        display = display[:500] + "\n  ... (truncated)"

    typer.echo(f"\n[APPROVAL] Agent wants: {tool_name}")
    typer.echo(f"  {display}")
    resp = input("Allow? [y/n/always]: ").strip().lower()

    try:
        from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny
    except ImportError:
        # Fallback for testing without SDK
        if resp in ("y", "always"):
            if resp == "always":
                context["auto_approve"] = True
            return {"continue_": True}
        return {"type": "deny", "reason": "User denied"}

    if resp == "always":
        context["auto_approve"] = True
        return PermissionResultAllow()
    if resp == "y":
        return PermissionResultAllow()
    return PermissionResultDeny(reason="User denied")


def _log_usage(
    agent: str,
    task_id: str | None,
    cost_usd: float,
    duration_s: float,
    status: str,
) -> None:
    """Append a usage entry to usage_log.jsonl."""
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "agent": agent,
        "task_id": task_id,
        "cost_usd": cost_usd,
        "duration_s": round(duration_s, 2),
        "status": status,
    }
    USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(USAGE_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


# --- Commands ---


@app.command()
def status() -> None:
    """Show task queue status."""
    queue = TaskQueue()
    tasks = queue.list_all()

    if not tasks:
        typer.echo("Task queue is empty.")
        return

    # Group by status
    by_status: dict[str, list[Task]] = {}
    for t in tasks:
        by_status.setdefault(t.status, []).append(t)

    for s in ["in_progress", "pending", "completed", "failed"]:
        group = by_status.get(s, [])
        if group:
            typer.echo(f"\n{s.upper()} ({len(group)}):")
            for t in group:
                deps = f" [depends: {', '.join(t.depends_on)}]" if t.depends_on else ""
                typer.echo(f"  {t.id}  {t.agent:20s}  {t.description[:60]}{deps}")

    typer.echo(f"\nTotal: {len(tasks)} tasks")


@app.command()
def plan(goal: str) -> None:
    """Create a plan by running the planner agent on a goal."""
    from agents.runner import AgentRunner

    runner = AgentRunner(PROJECT_ROOT, terminal_approval)

    typer.echo(f"Planning: {goal}")
    import time

    start = time.time()
    result = asyncio.run(runner.run_agent("planner", goal))
    duration = time.time() - start

    if result.error:
        typer.echo(f"Error: {result.error}", err=True)
        raise typer.Exit(1)

    typer.echo(f"\n{result.text}")
    _log_usage("planner", None, result.cost_usd, duration, "completed")
    typer.echo(f"\nCost: ${result.cost_usd:.4f}")


@app.command()
def ask(agent: str, prompt: str) -> None:
    """Run a single agent with a prompt."""
    from agents.runner import AgentRunner

    config = load_config()
    available = list_agents(config)
    if agent not in available:
        typer.echo(f"Unknown agent '{agent}'. Available: {', '.join(available)}", err=True)
        raise typer.Exit(1)

    runner = AgentRunner(PROJECT_ROOT, terminal_approval, config)

    typer.echo(f"Running {agent}...")
    import time

    start = time.time()
    result = asyncio.run(runner.run_agent(agent, prompt))
    duration = time.time() - start

    if result.error:
        typer.echo(f"Error: {result.error}", err=True)
        _log_usage(agent, None, result.cost_usd, duration, "failed")
        raise typer.Exit(1)

    typer.echo(f"\n{result.text}")
    _log_usage(agent, None, result.cost_usd, duration, "completed")
    typer.echo(f"\nCost: ${result.cost_usd:.4f}")


@app.command()
def run(task_id: str) -> None:
    """Run a specific task by ID."""
    from agents.runner import AgentRunner

    queue = TaskQueue()
    task = queue.get(task_id)
    if not task:
        typer.echo(f"Task {task_id} not found.", err=True)
        raise typer.Exit(1)

    if task.status == "completed":
        typer.echo(f"Task {task_id} is already completed.")
        return

    # Check dependencies
    all_tasks = queue.list_all()
    completed_ids = {t.id for t in all_tasks if t.status == "completed"}
    blocked = [d for d in task.depends_on if d not in completed_ids]
    if blocked:
        typer.echo(f"Task {task_id} blocked by: {', '.join(blocked)}", err=True)
        raise typer.Exit(1)

    config = load_config()
    runner = AgentRunner(PROJECT_ROOT, terminal_approval, config)

    # Check for resume session
    resume_session = task.session_id

    queue.update(task_id, status="in_progress", attempts=task.attempts + 1)
    typer.echo(f"Running task {task_id} ({task.agent}): {task.description}")

    import time

    start = time.time()
    result = asyncio.run(
        runner.run_agent(
            task.agent,
            task.description,
            task_id=task_id,
            resume_session=resume_session,
        )
    )
    duration = time.time() - start

    if result.error:
        queue.update(
            task_id,
            status="failed" if task.attempts + 1 >= task.max_attempts else "pending",
            last_error=result.error,
        )
        typer.echo(f"Error: {result.error}", err=True)
        _log_usage(task.agent, task_id, result.cost_usd, duration, "failed")
        raise typer.Exit(1)

    queue.update(
        task_id,
        status="completed",
        result=result.text[:5000],
        session_id=result.session_id,
    )
    _log_usage(task.agent, task_id, result.cost_usd, duration, "completed")
    typer.echo(f"\nCompleted. Cost: ${result.cost_usd:.4f}")


@app.command(name="run-all")
def run_all(agent: str = "") -> None:
    """Run all pending unblocked tasks, optionally filtered by agent."""
    from agents.runner import AgentRunner

    queue = TaskQueue()
    # Requeue interrupted tasks on startup
    requeued = queue.requeue_interrupted()
    if requeued:
        typer.echo(f"Requeued {len(requeued)} interrupted tasks: {', '.join(requeued)}")

    config = load_config()
    runner = AgentRunner(PROJECT_ROOT, terminal_approval, config)
    completed = 0

    while True:
        task = queue.get_next_unblocked(agent or None)
        if not task:
            break

        queue.update(task.id, status="in_progress", attempts=task.attempts + 1)
        typer.echo(f"\nRunning {task.id} ({task.agent}): {task.description}")

        import time

        start = time.time()
        result = asyncio.run(
            runner.run_agent(
                task.agent,
                task.description,
                task_id=task.id,
                resume_session=task.session_id,
            )
        )
        duration = time.time() - start

        if result.error:
            new_status = "failed" if task.attempts + 1 >= task.max_attempts else "pending"
            queue.update(task.id, status=new_status, last_error=result.error)
            typer.echo(f"  Failed: {result.error}")
            _log_usage(task.agent, task.id, result.cost_usd, duration, "failed")
        else:
            queue.update(
                task.id,
                status="completed",
                result=result.text[:5000],
                session_id=result.session_id,
            )
            completed += 1
            _log_usage(task.agent, task.id, result.cost_usd, duration, "completed")
            typer.echo(f"  Completed. Cost: ${result.cost_usd:.4f}")

    typer.echo(f"\nDone. {completed} tasks completed.")


@app.command()
def pipeline(name: str, target: str) -> None:
    """Run a named pipeline with a target (e.g., chapter file or feature)."""
    config = load_config()
    try:
        pipe = get_pipeline(name, config)
    except KeyError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None

    queue = TaskQueue()
    tasks: list[Task] = []
    prev_id: str | None = None

    for i, stage in enumerate(pipe.get("stages", [])):
        desc = stage["description_template"].format(target=target)
        task = Task(
            description=desc,
            agent=stage["agent"],
            task_type=stage.get("task_type", "generic"),
            depends_on=[prev_id] if prev_id else [],
            priority=len(pipe["stages"]) - i,  # Earlier stages = higher priority
        )
        tasks.append(task)

    added = queue.add_batch(tasks)
    # Wire up dependencies (IDs are assigned after add_batch)
    for i in range(1, len(added)):
        queue.add_dependency(added[i].id, added[i - 1].id)

    typer.echo(f"Pipeline '{name}' created {len(added)} tasks for target '{target}':")
    for t in added:
        deps = f" [after: {', '.join(t.depends_on)}]" if t.depends_on else ""
        typer.echo(f"  {t.id}  {t.agent:20s}  {t.description}{deps}")

    typer.echo("\nRun with: python -m agents.orchestrator run-all")


@app.command()
def rewind(task_id: str, snapshot_index: int = 0) -> None:
    """Rewind a task's file changes to a previous snapshot."""
    try:
        restored = rewind_task(task_id, snapshot_index)
        typer.echo(f"Restored {len(restored)} files:")
        for f in restored:
            typer.echo(f"  {f}")
    except (ValueError, FileNotFoundError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None


@app.command()
def usage() -> None:
    """Show usage statistics from usage_log.jsonl."""
    if not USAGE_LOG.exists():
        typer.echo("No usage data yet.")
        return

    entries = []
    with open(USAGE_LOG) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    if not entries:
        typer.echo("No usage data yet.")
        return

    total_cost = sum(e.get("cost_usd", 0) for e in entries)
    total_runs = len(entries)
    by_agent: dict[str, float] = {}
    for e in entries:
        agent = e.get("agent", "unknown")
        by_agent[agent] = by_agent.get(agent, 0) + e.get("cost_usd", 0)

    typer.echo(f"Total runs: {total_runs}")
    typer.echo(f"Total cost: ${total_cost:.4f}")
    typer.echo("\nBy agent:")
    for agent, cost in sorted(by_agent.items(), key=lambda x: -x[1]):
        count = sum(1 for e in entries if e.get("agent") == agent)
        typer.echo(f"  {agent:20s}  {count:3d} runs  ${cost:.4f}")


@app.command()
def validate() -> None:
    """Validate config.yaml and prompt files."""
    config = load_config()
    warnings = validate_config(config)
    if warnings:
        typer.echo("Warnings:")
        for w in warnings:
            typer.echo(f"  - {w}")
        raise typer.Exit(1)
    else:
        typer.echo("Config is valid. All agents and pipelines OK.")


@app.command(name="list-agents")
def list_agents_cmd() -> None:
    """List all configured agents."""
    config = load_config()
    agents = list_agents(config)
    typer.echo("Configured agents:")
    for name in agents:
        cfg = get_agent_config(name, config)
        typer.echo(
            f"  {name:20s}  model={cfg['model']:8s}  "
            f"turns={cfg['max_turns']:3d}  "
            f"budget=${cfg.get('max_budget_usd', 1.0):.2f}  "
            f"tools={len(cfg.get('allowed_tools', []))}"
        )


@app.command(name="list-pipelines")
def list_pipelines_cmd() -> None:
    """List all configured pipelines."""
    config = load_config()
    pipelines = list_pipelines(config)
    typer.echo("Configured pipelines:")
    for name in pipelines:
        pipe = get_pipeline(name, config)
        stages = len(pipe.get("stages", []))
        typer.echo(f"  {name:20s}  {stages} stages  {pipe.get('description', '')}")


def main() -> None:
    """Entry point for python -m agents.orchestrator."""
    app()


if __name__ == "__main__":
    main()
