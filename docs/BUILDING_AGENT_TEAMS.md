# Building Multi-Agent Teams with Claude Code SDK

A practical guide to building orchestrated AI agent teams for software projects.

---

## 1. Core Concept

Instead of one AI doing everything, you split work across **specialist agents** — each with a focused role, limited tools, and a clear prompt. An **orchestrator** manages the queue, dependencies, and execution order.

```
User → Orchestrator → Agent 1 (research) → Agent 2 (code) → Agent 3 (review)
```

Each agent is a **separate Claude Code subprocess** — isolated context, own tool permissions, own budget cap.

---

## 2. Architecture Overview

```
your-project/
├── agents/
│   ├── orchestrator.py      # CLI + task execution logic
│   ├── runner.py            # Spawns Claude Code subprocesses via SDK
│   ├── tasks.py             # Persistent task queue with file locking
│   ├── safety.py            # Security hooks (path sandbox, command blocking)
│   ├── checkpoints.py       # Snapshot/rollback support
│   ├── definitions.py       # Loads config.yaml
│   ├── tools.py             # Custom MCP tools agents can call
│   ├── config.yaml          # Agent definitions + pipelines
│   └── prompts/             # One .md system prompt per agent
│       ├── researcher.md
│       ├── engineer.md
│       ├── writer.md
│       └── reviewer.md
└── run_pipeline.sh          # Shell script for full pipeline runs
```

---

## 3. Agent Configuration (config.yaml)

Each agent gets: a model, turn limit, budget cap, allowed tools, and a description.

```yaml
agents:
  researcher:
    model: sonnet
    max_turns: 15
    max_budget_usd: 1.50
    permission_mode: default
    allowed_tools:
      - Read
      - Grep
      - Glob
      - WebFetch
    description: >-
      Searches literature, finds datasets, verifies references.
      Read-only — no file modifications.

  engineer:
    model: sonnet
    max_turns: 30
    max_budget_usd: 3.00
    permission_mode: default
    allowed_tools:
      - Read
      - Write
      - Edit
      - Bash
      - Grep
      - Glob
    description: >-
      Implements code, runs tests, builds features.
      Has Bash for running commands.

  writer:
    model: sonnet
    max_turns: 20
    max_budget_usd: 2.00
    permission_mode: default
    allowed_tools:
      - Read
      - Write
      - Edit
      - Grep
      - Glob
    description: >-
      Writes and updates documentation and reports.
      No Bash access — text editing only.

  reviewer:
    model: sonnet
    max_turns: 10
    max_budget_usd: 1.00
    permission_mode: default
    allowed_tools:
      - Read
      - Grep
      - Glob
    description: >-
      Reviews code and docs for quality, consistency, correctness.
      Read-only — flags issues but does not fix them.
```

### Key Design Principles

- **Least privilege**: Only give tools an agent actually needs. A reviewer doesn't need Write.
- **Budget caps**: Prevent runaway costs. A 30-turn engineer at $3 max won't bankrupt you.
- **Turn limits**: Prevent infinite loops. Most tasks finish in 5-15 turns.

---

## 4. Agent Prompts (prompts/*.md)

Each agent gets a system prompt that defines its personality, constraints, and output format.

**Example: `prompts/researcher.md`**

```markdown
# Researcher Agent

You are a research specialist. Your job is to find information, verify facts,
and summarize findings.

## Rules
- NEVER modify files. You are read-only.
- Always cite sources with URLs or DOIs.
- Output findings as structured markdown.
- If you cannot verify something, say so explicitly.

## Output Format
Write findings to a file at: docs/research/{topic}.md

## Context
- Project root: current working directory
- Read CLAUDE.md for project context before starting.
```

**Example: `prompts/engineer.md`**

```markdown
# Engineer Agent

You implement code changes based on task descriptions.

## Rules
- Read existing code before modifying it.
- Run tests after making changes.
- Follow existing code patterns and style.
- Do not refactor code outside the scope of your task.

## Workflow
1. Read the relevant files
2. Implement the changes
3. Run tests: `pytest tests/ -v`
4. If tests fail, fix and re-run
5. Summarize what you changed
```

---

## 5. Pipelines

Pipelines are ordered sequences of agent tasks. Define them in config.yaml:

```yaml
pipelines:
  feature:
    description: "Full feature development pipeline"
    stages:
      - agent: researcher
        task_type: research
        description_template: "Research best practices for {target}"
      - agent: engineer
        task_type: code
        description_template: "Implement {target}"
      - agent: engineer
        task_type: code
        description_template: "Write tests for {target}"
      - agent: reviewer
        task_type: review
        description_template: "Review {target} implementation"

  docs-update:
    description: "Documentation update pipeline"
    stages:
      - agent: writer
        task_type: writing
        description_template: "Update docs for {target}"
      - agent: reviewer
        task_type: review
        description_template: "Review updated docs for {target}"
```

Run with: `python -m agents.orchestrator pipeline feature "user authentication"`

---

## 6. Task Queue

Tasks are persisted to a JSON file with file locking (fcntl) for crash safety.

Each task has:
- **id**: Unique identifier
- **agent**: Which agent runs it
- **status**: pending → in_progress → completed / failed
- **depends_on**: List of task IDs that must finish first
- **priority**: Higher = runs first
- **max_attempts**: Retry count on failure

```json
{
  "id": "a1b2c3d4",
  "agent": "engineer",
  "task_type": "code",
  "description": "Implement user authentication",
  "status": "pending",
  "depends_on": ["x9y8z7w6"],
  "priority": 10,
  "attempt": 0,
  "max_attempts": 2
}
```

The orchestrator picks the next runnable task (pending, no unfinished dependencies, highest priority) and assigns it to the configured agent.

---

## 7. The Runner (Spawning Agents)

The runner creates a Claude Code subprocess for each task using the SDK:

```python
from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions

async def run_agent(agent_config, prompt, system_prompt):
    options = ClaudeAgentOptions(
        model=agent_config["model"],
        max_turns=agent_config["max_turns"],
        system_prompt=system_prompt,
        allowed_tools=agent_config["allowed_tools"],
        permission_mode=agent_config["permission_mode"],
        enable_file_checkpointing=True,
        hooks={
            "PreToolUse": [safety_hook]  # Security layer
        }
    )

    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)
        async for msg in client.receive_response():
            # Stream output, track cost, capture session_id
            print(msg.text)

    return {
        "cost": client.cost,
        "session_id": client.session_id
    }
```

Key points:
- Each agent is a **separate subprocess** — fully isolated
- The system prompt comes from `prompts/{agent}.md`
- Tools are restricted per agent config
- File checkpointing enables resume on failure
- Safety hooks intercept every tool call before execution

---

## 8. Safety Layer

A pre-tool-use hook that inspects every tool call before it executes:

```python
# safety.py — runs before every tool call

BLOCKED_COMMANDS = [
    "rm -rf", "git push --force", "DROP TABLE",
    "curl", "wget",  # no arbitrary downloads
]

ALLOWED_PATHS = [
    "/path/to/your/project/",  # only project files
]

def safety_hook(tool_name, tool_input):
    # 1. Path sandboxing
    if tool_name in ("Read", "Write", "Edit"):
        path = tool_input.get("file_path", "")
        if not any(path.startswith(p) for p in ALLOWED_PATHS):
            return deny(f"Path outside sandbox: {path}")

    # 2. Bash command blocking
    if tool_name == "Bash":
        cmd = tool_input.get("command", "")
        for blocked in BLOCKED_COMMANDS:
            if blocked in cmd:
                return deny(f"Blocked command: {blocked}")

    # 3. Rate limiting (e.g., max 5 WebFetch per agent)
    if tool_name == "WebFetch":
        if rate_limit_exceeded():
            return deny("WebFetch rate limit reached")

    return allow()
```

---

## 9. Shell Pipeline Runner

For running a full sequence non-interactively:

```bash
#!/bin/bash
# run_pipeline.sh — resumable multi-agent pipeline
cd /path/to/project
source .venv/bin/activate

START=${1:-1}

run_step() {
    local step=$1
    local agent=$2
    local prompt=$3

    if [ "$step" -lt "$START" ]; then
        echo "--- Step $step: SKIPPED ---"
        return
    fi

    # Cooldown to avoid API rate limits
    if [ "$step" -gt "$START" ]; then
        echo "--- Cooling down 90s ---"
        sleep 90
    fi

    echo "--- Step $step: $agent ---"
    echo "always" | python -m agents.orchestrator ask "$agent" "$prompt"
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "*** Step $step FAILED. Resume: bash run_pipeline.sh $step ***"
        exit $rc
    fi
}

run_step 1 researcher "Research X"
run_step 2 engineer   "Implement X"
run_step 3 writer     "Document X"
run_step 4 reviewer   "Review X"

echo "=== DONE ==="
```

Resume from step 3: `bash run_pipeline.sh 3`

---

## 10. Cost & Observability

Track every agent run in a JSONL log:

```jsonl
{"timestamp":"2026-03-01T10:00:00","agent":"researcher","task_id":"a1b2","cost_usd":0.42,"turns":8,"duration_s":45}
{"timestamp":"2026-03-01T10:02:00","agent":"engineer","task_id":"c3d4","cost_usd":1.87,"turns":22,"duration_s":120}
```

Query with: `python -m agents.orchestrator usage`

```
Total runs: 24
Total cost: $20.12

By agent:
  researcher    6 runs   $3.50
  engineer      8 runs  $12.40
  writer        5 runs   $2.80
  reviewer      5 runs   $1.42
```

---

## 11. Checkpoints & Rollback

Two layers of safety:

1. **SDK checkpoints**: Claude Code SDK saves session state. If an agent crashes mid-task, resume from where it left off using the session_id.

2. **File snapshots**: Before each agent runs, snapshot the files it might touch. If the agent makes bad changes, rewind:

```bash
python -m agents.orchestrator rewind <task_id>
```

This restores files to their pre-task state using the stored snapshot.

---

## 12. Bedrock Rate Limit Management

If using AWS Bedrock, be aware of quota mechanics:

- **Output tokens cost 5x quota** (1 generated token = 5 quota tokens)
- **Bedrock reserves quota upfront** based on `max_tokens`
- Without limits, default reservation is 64K tokens × 5 = 320K quota per request

**Essential settings** in `~/.claude/settings.json`:

```json
{
  "env": {
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096",
    "MAX_THINKING_TOKENS": "1024"
  }
}
```

**Pipeline pacing**: Add 60-90s sleep between agent steps to spread quota across time windows. Without this, 10+ sequential agents will exhaust your quota.

---

## 13. Choosing Your Agent Team

Start small. You don't need 13 agents. A minimal useful team:

| Agent | Role | Tools |
|-------|------|-------|
| **planner** | Breaks goals into tasks | Read, Grep, Glob |
| **engineer** | Writes code | Read, Write, Edit, Bash, Grep, Glob |
| **reviewer** | Checks quality | Read, Grep, Glob |

Scale up by adding specialists as needed:

| When you need... | Add this agent |
|---|---|
| Literature/API research | **researcher** (+ WebFetch) |
| Documentation writing | **writer** (Read, Write, Edit) |
| Style/tone editing | **editor** (Read, Write, Edit) |
| Test/lint enforcement | **qa** (+ Bash for pytest/linting) |
| Visualization/figures | **visualizer** (+ Bash for matplotlib) |

---

## 14. Dependencies

```
pip install claude-agent-sdk typer pyyaml
```

- **claude-agent-sdk**: Spawns Claude Code as subprocesses
- **typer**: CLI framework for the orchestrator
- **pyyaml**: Config parsing

The orchestrator must run from a **regular terminal**, not inside an existing Claude Code session (nested session detection blocks it).

---

## 15. Quick Start Checklist

1. Create `agents/config.yaml` with 2-3 agents
2. Write system prompts in `agents/prompts/`
3. Build a minimal orchestrator (or copy the pattern)
4. Set up safety hooks (path sandbox + command blocking)
5. Define one pipeline
6. Test with a single agent: `python -m agents.orchestrator ask engineer "Add a hello world endpoint"`
7. Run the pipeline end-to-end
8. Check costs and iterate on turn limits / budgets
