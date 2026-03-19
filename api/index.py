"""Vercel serverless entry point for the Stroke Decision Engine."""

import sys
from pathlib import Path

# Add src to path so stroke_engine is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from stroke_engine.api.main import app  # noqa: E402, F401
