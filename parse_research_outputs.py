#!/usr/bin/env python3
"""
Parse JSONL agent task outputs and extract the final assistant research reports.
"""
import json
import sys
from pathlib import Path


def extract_assistant_messages(jsonl_file):
    """Extract all assistant messages from a JSONL file."""
    assistant_messages = []

    with open(jsonl_file, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                if isinstance(data, dict) and data.get("role") == "assistant":
                    content = data.get("content", "")
                    if content:
                        assistant_messages.append(content)
            except json.JSONDecodeError as e:
                print(f"Warning: Could not parse line {line_num}: {e}", file=sys.stderr)
                continue

    return assistant_messages


def main():
    task_dir = Path(
        "/private/tmp/claude-502/-Users-jaimekruger-Desktop-Learning-stroke-decision-engine/tasks"
    )

    tasks = {
        "risk_screening": task_dir / "a137e7a28c43c393a.output",
        "followup": task_dir / "ae2ce9cc462ed58d4.output",
        "registry": task_dir / "ae0948bae13291581.output",
        "chw": task_dir / "ab7a7aa34f8709e3c.output",
    }

    output_dir = Path(
        "/Users/jaimekruger/Desktop/Learning/stroke-decision-engine/docs/research_extracts"
    )
    output_dir.mkdir(exist_ok=True)

    for task_name, task_file in tasks.items():
        print(f"\nProcessing {task_name}...")

        if not task_file.exists():
            print(f"  ERROR: File not found: {task_file}")
            continue

        messages = extract_assistant_messages(task_file)
        print(f"  Found {len(messages)} assistant messages")

        if messages:
            # Save the last (most comprehensive) assistant message
            output_file = output_dir / f"{task_name}_research.md"
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(f"# {task_name.replace('_', ' ').title()} Research\n\n")
                f.write(messages[-1])

            print(f"  Saved to: {output_file}")
            print(f"  Length: {len(messages[-1])} characters")


if __name__ == "__main__":
    main()
