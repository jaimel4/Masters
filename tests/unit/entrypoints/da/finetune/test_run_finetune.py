"""Unit tests for the fine-tuning CLI entrypoint.

Exercises the pure-Python portions of ``run_finetune``: arg parsing, device
resolution, architecture catalogue, checkpoint loading.  End-to-end training
with real DICOM data is out of scope here; that is covered by the core module
tests in ``tests/unit/ml/da/test_finetune.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Add project root so ``experiments`` package is importable from any cwd.
# Path: tests/unit/entrypoints/da/finetune/test_run_finetune.py -> parents[5] = repo root.
_ROOT = Path(__file__).resolve().parents[5]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from experiments.da.finetune.run_finetune import (  # noqa: E402
    ARCHITECTURES,
    CHECKPOINT_PATTERNS,
    build_arg_parser,
    build_model,
    load_rsna_checkpoint,
    resolve_device,
)

# ---------------------------------------------------------------------------
# Arg parser
# ---------------------------------------------------------------------------


class TestArgParser:
    def test_defaults(self):
        # --n-labelled is required; supply it explicitly.
        args = build_arg_parser().parse_args(["--n-labelled", "50"])
        assert args.architecture == "densenet121"
        assert args.epochs == 20
        assert args.batch_size == 16
        assert args.lr == pytest.approx(1e-5)
        assert args.n_labelled == 50
        assert args.n_eval == 100
        assert args.smoke_test is False
        assert args.platform == "auto"
        assert args.seed == 42

    def test_n_labelled_required(self):
        """--n-labelled is a required argument; omitting it must fail."""
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args([])

    def test_n_labelled_minus_one(self):
        """n_labelled=-1 means 'all available' and must parse as int -1."""
        args = build_arg_parser().parse_args(["--n-labelled", "-1"])
        assert args.n_labelled == -1

    def test_n_labelled_10(self):
        args = build_arg_parser().parse_args(["--n-labelled", "10"])
        assert args.n_labelled == 10

    def test_n_labelled_100(self):
        args = build_arg_parser().parse_args(["--n-labelled", "100"])
        assert args.n_labelled == 100

    def test_smoke_test_flag(self):
        args = build_arg_parser().parse_args(["--n-labelled", "10", "--smoke-test"])
        assert args.smoke_test is True

    def test_override_architecture(self):
        args = build_arg_parser().parse_args(["--n-labelled", "10", "--architecture", "resnet50"])
        assert args.architecture == "resnet50"

    def test_reject_unknown_architecture(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--n-labelled", "10", "--architecture", "bogus_arch"])

    def test_platform_override(self):
        args = build_arg_parser().parse_args(["--n-labelled", "10", "--platform", "chpc"])
        assert args.platform == "chpc"

    def test_numeric_parsing(self):
        args = build_arg_parser().parse_args(
            [
                "--n-labelled",
                "50",
                "--epochs",
                "15",
                "--batch-size",
                "8",
                "--lr",
                "5e-6",
                "--n-eval",
                "80",
                "--limit-slices-per-study",
                "5",
                "--seed",
                "123",
            ]
        )
        assert args.epochs == 15
        assert args.batch_size == 8
        assert args.lr == pytest.approx(5e-6)
        assert args.n_eval == 80
        assert args.limit_slices_per_study == 5
        assert args.seed == 123

    def test_no_skip_pretrained_argument(self):
        """--skip-pretrained must NOT exist in the fine-tuning baseline CLI.

        The baseline is defined as always starting from the RSNA checkpoint;
        a --skip-pretrained flag would let callers undermine the comparison.
        """
        p = build_arg_parser()
        # Check that the option is absent from the parser.
        option_strings = [opt for action in p._actions for opt in action.option_strings]
        assert "--skip-pretrained" not in option_strings, (
            "--skip-pretrained must not exist in run_finetune; "
            "the fine-tuning baseline is always initialised from the RSNA checkpoint."
        )

    def test_checkpoint_path_accepted(self):
        args = build_arg_parser().parse_args(
            ["--n-labelled", "10", "--checkpoint", "/some/path/model.pth"]
        )
        assert args.checkpoint == "/some/path/model.pth"


# ---------------------------------------------------------------------------
# Device resolution
# ---------------------------------------------------------------------------


class TestResolveDevice:
    def test_cpu(self):
        assert resolve_device("cpu") == torch.device("cpu")

    def test_cuda_type(self):
        dev = resolve_device("cuda")
        assert dev.type == "cuda"

    def test_auto_returns_device(self):
        dev = resolve_device("auto")
        assert dev.type in ("cuda", "cpu")


# ---------------------------------------------------------------------------
# Architecture catalogue
# ---------------------------------------------------------------------------


class TestArchitectureCatalogue:
    def test_checkpoint_pattern_per_arch(self):
        assert set(CHECKPOINT_PATTERNS.keys()) == set(ARCHITECTURES)
        for pat in CHECKPOINT_PATTERNS.values():
            assert pat.endswith(".pth")

    def test_all_three_architectures_present(self):
        assert "resnet50" in ARCHITECTURES
        assert "densenet121" in ARCHITECTURES
        assert "efficientnet_b3" in ARCHITECTURES


# ---------------------------------------------------------------------------
# build_model
# ---------------------------------------------------------------------------


class TestBuildModel:
    @pytest.mark.parametrize("arch", ARCHITECTURES)
    def test_instantiates_every_architecture(self, arch):
        """Each architecture can be built without downloading weights."""
        model = build_model(arch, pretrained=False)
        assert isinstance(model, nn.Module)
        with torch.no_grad():
            out = model(torch.randn(1, 3, 224, 224))
        assert out.shape == (1, 6)

    def test_unknown_architecture_raises(self):
        with pytest.raises(ValueError, match="Unknown architecture"):
            build_model("my_net")


# ---------------------------------------------------------------------------
# load_rsna_checkpoint
# ---------------------------------------------------------------------------


class TestLoadRsnaCheckpoint:
    def test_load_raw_state_dict(self, tmp_path):
        model = build_model("resnet50", pretrained=False)
        ckpt = tmp_path / "raw.pth"
        torch.save(model.state_dict(), ckpt)

        target = build_model("resnet50", pretrained=False)
        for p in target.parameters():
            p.data.fill_(99.0)

        load_rsna_checkpoint(target, ckpt, torch.device("cpu"))
        for k in model.state_dict():
            a, b = model.state_dict()[k], target.state_dict()[k]
            if torch.is_floating_point(a):
                torch.testing.assert_close(a, b)

    def test_load_state_dict_key(self, tmp_path):
        model = build_model("resnet50", pretrained=False)
        ckpt = tmp_path / "wrapped.pth"
        torch.save({"state_dict": model.state_dict()}, ckpt)

        target = build_model("resnet50", pretrained=False)
        for p in target.parameters():
            p.data.fill_(0.0)
        load_rsna_checkpoint(target, ckpt, torch.device("cpu"))
        for k in model.state_dict():
            a, b = model.state_dict()[k], target.state_dict()[k]
            if torch.is_floating_point(a):
                torch.testing.assert_close(a, b)

    def test_load_model_key(self, tmp_path):
        model = build_model("resnet50", pretrained=False)
        ckpt = tmp_path / "model_key.pth"
        torch.save({"model": model.state_dict(), "epoch": 5}, ckpt)
        target = build_model("resnet50", pretrained=False)
        load_rsna_checkpoint(target, ckpt, torch.device("cpu"))
        # No exception == pass.

    def test_arch_mismatch_does_not_crash(self, tmp_path):
        """Loading ResNet-50 weights into DenseNet-121 logs warnings but does not crash."""
        resnet = build_model("resnet50", pretrained=False)
        ckpt = tmp_path / "resnet.pth"
        torch.save(resnet.state_dict(), ckpt)
        dense = build_model("densenet121", pretrained=False)
        load_rsna_checkpoint(dense, ckpt, torch.device("cpu"))
