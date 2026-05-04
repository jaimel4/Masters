"""Platform-agnostic orchestration for ML experiments (Kaggle / CHPC / local).

Every DA, FL, and UQ experiment uses the same pattern:

    from stroke_engine.ml.platform import (
        detect_platform, resolve_paths, seed_everything, run_metadata
    )

    platform = detect_platform()
    paths = resolve_paths(platform)
    seed_everything(seed=42)
    meta = run_metadata(platform=platform, config=config_dict, paths=paths)
    # ... run the experiment, write results + meta to paths.output_dir ...

The same code runs on a Kaggle P100 kernel, a CHPC Lengau PBS GPU job, or
a local smoke test, because this module hides platform-specific quirks
(mount point layout, working-directory conventions, GPU availability).

§6.5/§6.6/§6.7 of the research roadmap.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform as _sys_platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import numpy as np

    _NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    _NUMPY_AVAILABLE = False

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


PLATFORMS = ("kaggle", "chpc", "local")


# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------


def detect_platform() -> str:
    """Return the current runtime platform.

    Priority order:
      1. ``STROKE_ENGINE_PLATFORM`` env var (for explicit overrides / testing)
      2. Kaggle: ``/kaggle/input`` mount present
      3. CHPC: ``PBS_JOBID`` env var present (set only inside a PBS Pro job)
         or hostname starts with ``login`` / ``cnode`` / ``sched`` (Lengau nodes)
      4. Otherwise: ``"local"``
    """
    override = os.environ.get("STROKE_ENGINE_PLATFORM", "").strip().lower()
    if override:
        if override not in PLATFORMS:
            raise ValueError(f"STROKE_ENGINE_PLATFORM={override!r} not in {PLATFORMS}")
        return override

    if Path("/kaggle/input").exists():
        return "kaggle"

    if os.environ.get("PBS_JOBID"):
        return "chpc"

    host = _sys_platform.node().lower()
    if host.startswith(("login", "cnode", "sched")) and Path("/mnt/lustre/users").exists():
        return "chpc"

    return "local"


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


@dataclass
class ExperimentPaths:
    """Canonical directories used by every ML experiment.

    Attributes:
        platform: One of ``"kaggle"``, ``"chpc"``, or ``"local"``.
        rsna_root: Root directory containing RSNA ICH DICOMs + ``stage_2_train.csv``.
            On Kaggle this is the competition mount; on CHPC / local it is a
            lustre or project-relative copy.
        cq500_root: Root directory containing CQ500 DICOMs (used for external
            validation and as DA target domain).  May not exist in all
            environments (raise at use-time rather than at resolution).
        checkpoint_dir: Where pre-trained ``.pth`` files live (DenseNet-121,
            EfficientNet-B3, ResNet-50 ICH checkpoints + aleatoric + ensemble
            seeds).  Discover via :func:`find_file` rather than hardcoding.
        output_dir: Where per-experiment artefacts (metrics, checkpoints,
            figures) are written.  Always safe to create.
        cache_dir: Scratch directory for large intermediates (feature caches,
            pre-extracted arrays).  Caller must clean up.
    """

    platform: str
    rsna_root: Path
    cq500_root: Path
    checkpoint_dir: Path
    output_dir: Path
    cache_dir: Path

    def ensure_output_dirs(self) -> None:
        """Create ``output_dir`` and ``cache_dir`` if they don't exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> dict[str, str]:
        """Serialise paths to strings (for JSON metadata)."""
        return {
            "platform": self.platform,
            "rsna_root": str(self.rsna_root),
            "cq500_root": str(self.cq500_root),
            "checkpoint_dir": str(self.checkpoint_dir),
            "output_dir": str(self.output_dir),
            "cache_dir": str(self.cache_dir),
        }


def _kaggle_paths(experiment_name: str) -> ExperimentPaths:
    input_root = Path("/kaggle/input")
    working = Path("/kaggle/working")
    return ExperimentPaths(
        platform="kaggle",
        rsna_root=input_root / "rsna-intracranial-hemorrhage-detection",
        # CQ500 mount slug isn't stable; caller should discover via find_file
        # if this path doesn't resolve.
        cq500_root=input_root / "cq500-preprocessed",
        # Any attached dataset containing .pth files (resnet50, densenet,
        # aleatoric, ensembles) — discover via find_file at runtime.
        checkpoint_dir=input_root / "rsna-ich-resnet50-checkpoint",
        output_dir=working / experiment_name,
        cache_dir=working / "cache" / experiment_name,
    )


def _chpc_paths(experiment_name: str) -> ExperimentPaths:
    """CHPC Lengau layout under /mnt/lustre/users/$USER."""
    user = os.environ.get("USER", "jkruger2")
    lustre = Path("/mnt/lustre/users") / user
    # Allow the job to write into the submission directory if PBS_O_WORKDIR set.
    pbs_workdir = os.environ.get("PBS_O_WORKDIR")
    output_root = Path(pbs_workdir) if pbs_workdir else lustre / "results"
    return ExperimentPaths(
        platform="chpc",
        rsna_root=lustre / "data" / "rsna",
        cq500_root=lustre / "data" / "cq500",
        checkpoint_dir=lustre / "checkpoints",
        output_dir=output_root / experiment_name,
        cache_dir=lustre / "cache" / experiment_name,
    )


def _local_paths(experiment_name: str) -> ExperimentPaths:
    """Local dev: project-relative paths for smoke tests."""
    # Walk up from this file to find the project root (has pyproject.toml).
    here = Path(__file__).resolve()
    project_root = here
    for _ in range(6):
        project_root = project_root.parent
        if (project_root / "pyproject.toml").exists():
            break
    return ExperimentPaths(
        platform="local",
        rsna_root=project_root / "data" / "rsna",
        cq500_root=project_root / "data" / "cq500",
        checkpoint_dir=project_root / "experiments" / "notebooks" / "kaggle-dataset-checkpoint",
        output_dir=project_root / "experiments" / "results" / experiment_name,
        cache_dir=project_root / ".cache" / experiment_name,
    )


def resolve_paths(
    platform: str | None = None,
    experiment_name: str = "default",
    overrides: dict[str, str | Path] | None = None,
) -> ExperimentPaths:
    """Resolve canonical paths for the current or specified platform.

    Args:
        platform: Force a specific platform ("kaggle" / "chpc" / "local").
            If None, auto-detects via :func:`detect_platform`.
        experiment_name: Subdirectory name appended to ``output_dir`` and
            ``cache_dir`` so multiple experiments don't collide.
        overrides: Optional dict of field-name -> path to override any
            resolved path (useful for unit tests and ad-hoc runs).

    Returns:
        :class:`ExperimentPaths` with all five canonical paths resolved.
    """
    platform = platform or detect_platform()
    if platform == "kaggle":
        paths = _kaggle_paths(experiment_name)
    elif platform == "chpc":
        paths = _chpc_paths(experiment_name)
    elif platform == "local":
        paths = _local_paths(experiment_name)
    else:
        raise ValueError(f"Unknown platform: {platform}")

    if overrides:
        for key, val in overrides.items():
            if not hasattr(paths, key):
                raise ValueError(
                    f"ExperimentPaths has no field {key!r}; "
                    f"valid fields: {list(paths.__dataclass_fields__.keys())}"
                )
            setattr(paths, key, Path(val))

    return paths


def find_file(root: Path, pattern: str, *, required: bool = True) -> Path | None:
    """Recursively search ``root`` for the first match of ``pattern``.

    Kaggle and CHPC mount dataset contents at unpredictable nested paths;
    ``rglob`` is the only reliable way to locate artefacts.

    Args:
        root: Starting directory (e.g., ``paths.checkpoint_dir``).
        pattern: Glob pattern (e.g., ``"aleatoric_densenet121.pth"``).
        required: If True, raise :class:`FileNotFoundError` when no match.

    Returns:
        The first matching :class:`Path`, or ``None`` when ``required=False``
        and no match is found.
    """
    root = Path(root)
    if not root.exists():
        if required:
            raise FileNotFoundError(f"find_file root does not exist: {root}")
        return None
    for match in root.rglob(pattern):
        return match
    if required:
        raise FileNotFoundError(f"No match for pattern {pattern!r} under {root}")
    return None


def find_all(root: Path, pattern: str) -> list[Path]:
    """Return every match of ``pattern`` under ``root`` (empty list if none)."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(root.rglob(pattern))


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, numpy, and torch RNGs for reproducible experiments.

    Args:
        seed: Non-negative integer seed.
        deterministic: If True, additionally set ``torch.backends.cudnn.deterministic``
            and ``torch.use_deterministic_algorithms(True, warn_only=True)``.
            This is necessary for bit-identical runs but may slow training
            ~10-20 % on some architectures.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if _NUMPY_AVAILABLE:
        np.random.seed(seed)
    if _TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # warn_only=True lets ops without deterministic kernels fall back
            # without crashing — required for ConvTranspose, some interp modes.
            # Older torch versions lack warn_only kwarg.
            with contextlib.suppress(AttributeError, TypeError):
                torch.use_deterministic_algorithms(True, warn_only=True)


# ---------------------------------------------------------------------------
# Run metadata (attached to every results JSON)
# ---------------------------------------------------------------------------


@dataclass
class RunMetadata:
    """Context block written alongside every experiment's results.

    Lets future-you (or an examiner) tell which git revision / platform /
    environment produced a given metrics file.  Always serialised as JSON.
    """

    experiment: str
    platform: str
    started_utc: str
    git_sha: str
    git_dirty: bool
    hostname: str
    python_version: str
    torch_version: str | None
    cuda_available: bool
    cuda_version: str | None
    gpu_name: str | None
    seed: int | None
    config: dict[str, Any] = field(default_factory=dict)
    paths: dict[str, str] = field(default_factory=dict)

    def to_json(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, default=str))


def _git_sha_and_dirty() -> tuple[str, bool]:
    """Return (short SHA, is-dirty) — or ("unknown", False) outside a git repo."""
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            .decode()
            .strip()
        )
        status = (
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            .decode()
            .strip()
        )
        return sha, bool(status)
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown", False


def _gpu_name() -> str | None:
    """Return the first GPU name via nvidia-smi, or None if unavailable."""
    try:
        out = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            .decode()
            .strip()
        )
        return out.splitlines()[0] if out else None
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def run_metadata(
    experiment: str,
    platform: str | None = None,
    config: dict[str, Any] | None = None,
    paths: ExperimentPaths | None = None,
    seed: int | None = None,
) -> RunMetadata:
    """Capture a reproducibility snapshot for an experiment run.

    Call at the start of every run, write to ``paths.output_dir / "meta.json"``
    once artefacts are in place.  The block records git SHA, host, CUDA
    versions, and the full config dict so results can be traced back to the
    exact code + data state that produced them.
    """
    platform = platform or detect_platform()
    sha, dirty = _git_sha_and_dirty()
    torch_version = torch.__version__ if _TORCH_AVAILABLE else None
    cuda_available = bool(_TORCH_AVAILABLE and torch.cuda.is_available())
    cuda_version = torch.version.cuda if _TORCH_AVAILABLE and cuda_available else None

    return RunMetadata(
        experiment=experiment,
        platform=platform,
        started_utc=datetime.now(UTC).isoformat(),
        git_sha=sha,
        git_dirty=dirty,
        hostname=_sys_platform.node(),
        python_version=sys.version.split()[0],
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_name=_gpu_name(),
        seed=seed,
        config=dict(config or {}),
        paths=paths.as_dict() if paths else {},
    )


__all__ = [
    "PLATFORMS",
    "ExperimentPaths",
    "RunMetadata",
    "detect_platform",
    "find_all",
    "find_file",
    "resolve_paths",
    "run_metadata",
    "seed_everything",
]
