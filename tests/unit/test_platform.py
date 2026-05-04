"""Tests for the ML platform module (Kaggle / CHPC / local resolver)."""

from __future__ import annotations

import json
import os
import random

import numpy as np
import pytest
import torch

from stroke_engine.ml.platform import (
    PLATFORMS,
    ExperimentPaths,
    detect_platform,
    find_all,
    find_file,
    resolve_paths,
    run_metadata,
    seed_everything,
)

# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------


class TestDetectPlatform:
    def test_override_env_var(self, monkeypatch):
        for p in PLATFORMS:
            monkeypatch.setenv("STROKE_ENGINE_PLATFORM", p)
            assert detect_platform() == p

    def test_override_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("STROKE_ENGINE_PLATFORM", "Kaggle")
        assert detect_platform() == "kaggle"

    def test_invalid_override_raises(self, monkeypatch):
        monkeypatch.setenv("STROKE_ENGINE_PLATFORM", "bogus")
        with pytest.raises(ValueError, match="STROKE_ENGINE_PLATFORM"):
            detect_platform()

    def test_detects_local_when_no_markers(self, monkeypatch):
        monkeypatch.delenv("STROKE_ENGINE_PLATFORM", raising=False)
        monkeypatch.delenv("PBS_JOBID", raising=False)
        # Patch the Path("/kaggle/input").exists() by monkeypatching platform module.
        import stroke_engine.ml.platform as plat

        real_path = plat.Path

        def fake_path(x):
            if x == "/kaggle/input":
                p = real_path("/nonexistent-kaggle-marker-xyz")
                return p
            if x == "/mnt/lustre/users":
                p = real_path("/nonexistent-lustre-marker-xyz")
                return p
            return real_path(x)

        monkeypatch.setattr(plat, "Path", fake_path)
        assert detect_platform() == "local"

    def test_detects_chpc_via_pbs_jobid(self, monkeypatch):
        monkeypatch.delenv("STROKE_ENGINE_PLATFORM", raising=False)
        monkeypatch.setenv("PBS_JOBID", "7222517.sched01")
        import stroke_engine.ml.platform as plat

        # Make Kaggle marker absent so PBS_JOBID wins.
        real_path = plat.Path
        monkeypatch.setattr(
            plat,
            "Path",
            lambda x: real_path("/nope") if x == "/kaggle/input" else real_path(x),
        )
        assert detect_platform() == "chpc"


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


class TestResolvePaths:
    def test_local_paths_project_relative(self, monkeypatch):
        monkeypatch.setenv("STROKE_ENGINE_PLATFORM", "local")
        paths = resolve_paths(experiment_name="my_experiment")
        assert paths.platform == "local"
        assert paths.output_dir.name == "my_experiment"
        assert "results" in str(paths.output_dir)

    def test_kaggle_paths(self):
        paths = resolve_paths(platform="kaggle", experiment_name="run42")
        assert paths.platform == "kaggle"
        assert str(paths.output_dir).startswith("/kaggle/working")
        assert str(paths.rsna_root).startswith("/kaggle/input")

    def test_chpc_paths_uses_user_env(self, monkeypatch):
        monkeypatch.setenv("USER", "testuser")
        monkeypatch.delenv("PBS_O_WORKDIR", raising=False)
        paths = resolve_paths(platform="chpc", experiment_name="job1")
        assert paths.platform == "chpc"
        assert "testuser" in str(paths.rsna_root)
        assert "testuser" in str(paths.output_dir)

    def test_chpc_output_uses_pbs_workdir_when_set(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PBS_O_WORKDIR", str(tmp_path))
        paths = resolve_paths(platform="chpc", experiment_name="job2")
        assert str(paths.output_dir).startswith(str(tmp_path))

    def test_unknown_platform_raises(self):
        with pytest.raises(ValueError, match="Unknown platform"):
            resolve_paths(platform="mars")

    def test_overrides_replace_fields(self, tmp_path):
        override = tmp_path / "custom_ckpt"
        paths = resolve_paths(
            platform="local",
            experiment_name="e",
            overrides={"checkpoint_dir": override},
        )
        assert paths.checkpoint_dir == override

    def test_invalid_override_field_raises(self):
        with pytest.raises(ValueError, match="no field"):
            resolve_paths(
                platform="local",
                overrides={"does_not_exist": "/tmp"},
            )

    def test_ensure_output_dirs_creates(self, tmp_path):
        paths = ExperimentPaths(
            platform="local",
            rsna_root=tmp_path / "rsna",
            cq500_root=tmp_path / "cq500",
            checkpoint_dir=tmp_path / "ckpts",
            output_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
        )
        assert not paths.output_dir.exists()
        paths.ensure_output_dirs()
        assert paths.output_dir.exists()
        assert paths.cache_dir.exists()

    def test_as_dict_serialisable(self, tmp_path):
        paths = ExperimentPaths(
            platform="local",
            rsna_root=tmp_path / "rsna",
            cq500_root=tmp_path / "cq500",
            checkpoint_dir=tmp_path / "ckpts",
            output_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
        )
        d = paths.as_dict()
        json.dumps(d)  # must not raise
        assert d["platform"] == "local"


class TestFindFile:
    def test_finds_file_in_subdir(self, tmp_path):
        target = tmp_path / "nested" / "deep" / "aleatoric_densenet121.pth"
        target.parent.mkdir(parents=True)
        target.touch()
        found = find_file(tmp_path, "aleatoric_densenet121.pth")
        assert found == target

    def test_raises_when_required_and_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            find_file(tmp_path, "does_not_exist.pth")

    def test_returns_none_when_not_required(self, tmp_path):
        result = find_file(tmp_path, "does_not_exist.pth", required=False)
        assert result is None

    def test_nonexistent_root_required(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="root does not exist"):
            find_file(tmp_path / "missing", "*.pth")

    def test_nonexistent_root_not_required(self, tmp_path):
        assert find_file(tmp_path / "missing", "*.pth", required=False) is None

    def test_glob_pattern(self, tmp_path):
        (tmp_path / "a.pth").touch()
        (tmp_path / "b.pth").touch()
        found = find_file(tmp_path, "*.pth")
        assert found.suffix == ".pth"


class TestFindAll:
    def test_returns_all_matches_sorted(self, tmp_path):
        (tmp_path / "c.pth").touch()
        (tmp_path / "a.pth").touch()
        (tmp_path / "b.pth").touch()
        results = find_all(tmp_path, "*.pth")
        assert [p.name for p in results] == ["a.pth", "b.pth", "c.pth"]

    def test_empty_list_if_nothing_found(self, tmp_path):
        assert find_all(tmp_path, "*.xyz") == []

    def test_nonexistent_root_returns_empty(self, tmp_path):
        assert find_all(tmp_path / "missing", "*") == []


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


class TestSeedEverything:
    def test_rejects_negative_seed(self):
        with pytest.raises(ValueError, match="non-negative"):
            seed_everything(-1)

    def test_python_random_reproducible(self):
        seed_everything(42)
        a = [random.random() for _ in range(5)]
        seed_everything(42)
        b = [random.random() for _ in range(5)]
        assert a == b

    def test_numpy_reproducible(self):
        seed_everything(7)
        a = np.random.randn(4)
        seed_everything(7)
        b = np.random.randn(4)
        np.testing.assert_array_equal(a, b)

    def test_torch_reproducible(self):
        seed_everything(123)
        a = torch.randn(4)
        seed_everything(123)
        b = torch.randn(4)
        torch.testing.assert_close(a, b)

    def test_sets_cudnn_deterministic(self):
        seed_everything(0, deterministic=True)
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False

    def test_non_deterministic_skips_cudnn_flags(self):
        torch.backends.cudnn.benchmark = True
        seed_everything(0, deterministic=False)
        # Should not have been forced to False.
        assert torch.backends.cudnn.benchmark is True

    def test_pythonhashseed_env(self):
        seed_everything(99)
        assert os.environ["PYTHONHASHSEED"] == "99"


# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------


class TestRunMetadata:
    def test_basic_fields_populated(self):
        meta = run_metadata(
            experiment="test_exp",
            platform="local",
            config={"lr": 0.01, "epochs": 3},
            seed=42,
        )
        assert meta.experiment == "test_exp"
        assert meta.platform == "local"
        assert meta.seed == 42
        assert meta.config == {"lr": 0.01, "epochs": 3}
        assert meta.python_version
        assert meta.hostname

    def test_to_json_writes_file(self, tmp_path):
        meta = run_metadata(experiment="e", platform="local", seed=1)
        out = tmp_path / "subdir" / "meta.json"
        meta.to_json(out)
        assert out.exists()
        data = json.loads(out.read_text())
        assert data["experiment"] == "e"
        assert data["seed"] == 1

    def test_includes_paths(self, tmp_path):
        paths = ExperimentPaths(
            platform="local",
            rsna_root=tmp_path / "r",
            cq500_root=tmp_path / "c",
            checkpoint_dir=tmp_path / "k",
            output_dir=tmp_path / "o",
            cache_dir=tmp_path / "a",
        )
        meta = run_metadata(experiment="e", platform="local", paths=paths)
        assert meta.paths["rsna_root"] == str(tmp_path / "r")

    def test_git_sha_returned(self):
        """Running inside the project git repo should resolve a SHA."""
        meta = run_metadata(experiment="e", platform="local")
        # Either a 7+ char SHA or the fallback "unknown".
        assert len(meta.git_sha) >= 4

    def test_defaults_when_no_config(self):
        meta = run_metadata(experiment="e", platform="local")
        assert meta.config == {}
        assert meta.paths == {}

    def test_torch_fields_when_available(self):
        meta = run_metadata(experiment="e", platform="local")
        # torch is installed in this env.
        assert meta.torch_version is not None
        assert isinstance(meta.cuda_available, bool)
