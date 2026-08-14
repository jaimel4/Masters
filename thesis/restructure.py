#!/usr/bin/env python3
"""
Combine the thesis from 11 chapters to 7, per Dr Ngxande's 9 Aug 2026 plan.

    new 1  <- old 1                    Introduction
    new 2  <- old 2 + 3 + 4 + 5        Fundamentals and Related Work
    new 3  <- old 6                    Haemorrhagic Stroke Detection
    new 4  <- old 7                    Ischaemic Stroke Detection
    new 5  <- old 8                    Clinical Decision Engines and System Design
    new 6  <- old 9 + 10               Platform Implementation and Deployment
    new 7  <- old 11                   Conclusion

Absorbed chapters are demoted one heading level and keep their \\label so the
398 existing cross-references still resolve. Prose that calls a demoted chapter
"Chapter~\\ref{...}" is rewritten to "Section~\\ref{...}".

This script only MOVES content. Condensing is a separate pass.

Usage (from thesis/):  python restructure.py
"""

import re
import shutil
import subprocess
from pathlib import Path

CH = Path("chapters")

# Chapters that become sections inside a merged chapter, and the label they carry.
DEMOTED_LABELS = [
    "ch:deep-learning",
    "ch:brain-imaging",
    "ch:stroke-sa",
    "ch:related-work",
    "ch:telestroke",
    "ch:architecture",
]

MERGES = [
    {
        "out": "02-fundamentals.tex",
        "title": "Fundamentals and Related Work",
        "label": "ch:fundamentals",
        "parts": [
            "02-deep-learning.tex",
            "03-brain-imaging.tex",
            "04-stroke-sa-context.tex",
            "05-related-work.tex",
        ],
    },
    {
        "out": "06-platform.tex",
        "title": "Platform Implementation and Deployment",
        "label": "ch:platform",
        "parts": [
            "09-telestroke-platform.tex",
            "10-architecture-deployment.tex",
        ],
    },
]

RENAMES = [
    ("06-haemorrhagic-detection.tex", "03-haemorrhagic-detection.tex"),
    ("07-ischaemic-detection.tex", "04-ischaemic-detection.tex"),
    ("08-decision-engines.tex", "05-decision-engines.tex"),
    ("11-conclusion.tex", "07-conclusion.tex"),
]

# Deepest first, so a single pass cannot demote the same heading twice.
DEMOTE = [
    (r"\\subsubsection\*?\{", r"\\paragraph{"),
    (r"\\subsection\*?\{", r"\\subsubsection{"),
    (r"\\section\*?\{", r"\\subsection{"),
    (r"\\chapter\*?\{", r"\\section{"),
]


def demote(text: str) -> str:
    """Lower every sectioning command by one level, deepest first."""
    placeholder = {}
    for i, (pat, rep) in enumerate(DEMOTE):
        token = f"@@DEMOTE{i}@@"
        placeholder[token] = rep
        text = re.sub(pat, token, text)
    for token, rep in placeholder.items():
        text = text.replace(token, rep.replace("\\\\", "\\"))
    return text


def merge(spec: dict) -> None:
    body = [
        f"\\chapter{{{spec['title']}}}",
        f"\\label{{{spec['label']}}}",
        "",
    ]
    for part in spec["parts"]:
        src = CH / part
        text = src.read_text()
        text = demote(text)
        body.append(f"% ---- from {part} ----")
        body.append(text.strip())
        body.append("")
    (CH / spec["out"]).write_text("\n".join(body) + "\n")
    for part in spec["parts"]:
        subprocess.run(["git", "rm", "-q", str(CH / part)], check=True)
    print(f"  built {spec['out']} from {len(spec['parts'])} chapters")


def fix_refs() -> None:
    """A demoted chapter is now a section; prose must say so."""
    targets = list(CH.glob("*.tex")) + list(Path("front").glob("*.tex"))
    targets += list(Path("appendices").glob("*.tex"))
    total = 0
    for f in targets:
        text = original = f.read_text()
        for label in DEMOTED_LABELS:
            text = text.replace(f"Chapter~\\ref{{{label}}}", f"Section~\\ref{{{label}}}")
        # Mixed plural references, handled explicitly.
        text = text.replace(
            "Chapters~\\ref{ch:decision-engines} and~\\ref{ch:telestroke}",
            "Chapter~\\ref{ch:decision-engines} and Section~\\ref{ch:telestroke}",
        )
        text = text.replace(
            "Chapters~\\ref{ch:stroke-sa} and~\\ref{ch:related-work}",
            "Sections~\\ref{ch:stroke-sa} and~\\ref{ch:related-work}",
        )
        if text != original:
            f.write_text(text)
            total += 1
    print(f"  rewrote chapter->section references in {total} files")


def update_main() -> None:
    main = Path("main.tex")
    text = main.read_text()
    old_block = "\n".join(
        f"\\include{{chapters/{n}}}"
        for n in [
            "01-introduction",
            "02-deep-learning",
            "03-brain-imaging",
            "04-stroke-sa-context",
            "05-related-work",
            "06-haemorrhagic-detection",
            "07-ischaemic-detection",
            "08-decision-engines",
            "09-telestroke-platform",
            "10-architecture-deployment",
            "11-conclusion",
        ]
    )
    new_block = "\n".join(
        f"\\include{{chapters/{n}}}"
        for n in [
            "01-introduction",
            "02-fundamentals",
            "03-haemorrhagic-detection",
            "04-ischaemic-detection",
            "05-decision-engines",
            "06-platform",
            "07-conclusion",
        ]
    )
    if old_block not in text:
        raise SystemExit("main.tex include block not found — aborting, nothing changed")
    main.write_text(text.replace(old_block, new_block))
    print("  updated main.tex includes (11 -> 7)")


def retitle() -> None:
    """Apply the chapter title the advisor asked for."""
    f = CH / "05-decision-engines.tex"
    text = f.read_text()
    text = text.replace(
        "\\chapter{Clinical Decision Support Engines}",
        "\\chapter{Clinical Decision Engines and System Design}",
    )
    f.write_text(text)
    print("  retitled new Chapter 5")


if __name__ == "__main__":
    if not CH.exists():
        raise SystemExit("run this from the thesis/ directory")
    print("Restructuring 11 -> 7 chapters")
    for spec in MERGES:
        merge(spec)
    for old, new in RENAMES:
        shutil.move(CH / old, CH / new)
    print(f"  renamed {len(RENAMES)} chapters")
    retitle()
    fix_refs()
    update_main()
    print("Done. Rebuild and check for undefined references.")
