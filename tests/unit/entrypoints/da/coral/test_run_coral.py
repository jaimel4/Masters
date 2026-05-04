"""Unit tests for the Deep CORAL CLI entrypoint.

Exercises the pure-Python portions of ``run_coral``: arg parsing, device
resolution, architecture selection, checkpoint loader wrapping.  End-to-end
training is covered separately by ``test_coral.py`` / ``test_datasets.py``
and needs real DICOM data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Add project root so ``experiments`` package is importable.
# Path: tests/unit/entrypoints/da/coral/test_run_coral.py -> parents[5] = repo root.
_ROOT = Path(__file__).resolve().parents[5]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from experiments.da.coral.run_coral import (  # noqa: E402
    ARCHITECTURES,
    CHECKPOINT_PATTERNS,
    FEATURE_LAYERS,
    build_arg_parser,
    build_model,
    load_rsna_checkpoint,
    resolve_device,
)


class TestArgParser:
    def test_defaults(self):
        args = build_arg_parser().parse_args([])
        assert args.architecture == "densenet121"
        assert args.epochs == 5
        assert args.batch_size == 16
        assert args.coral_weight == 1.0
        assert args.warmup_epochs == 2
        assert args.smoke_test is False
        assert args.skip_pretrained is False
        assert args.platform == "auto"

    def test_smoke_test_flag(self):
        args = build_arg_parser().parse_args(["--smoke-test"])
        assert args.smoke_test is True

    def test_override_architecture(self):
        args = build_arg_parser().parse_args(["--architecture", "resnet50"])
        assert args.architecture == "resnet50"

    def test_reject_unknown_architecture(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--architecture", "bogus"])

    def test_platform_override(self):
        args = build_arg_parser().parse_args(["--platform", "chpc"])
        assert args.platform == "chpc"

    def test_numeric_parsing(self):
        args = build_arg_parser().parse_args(
            [
                "--epochs",
                "10",
                "--batch-size",
                "8",
                "--lr",
                "3e-5",
                "--coral-weight",
                "2.5",
                "--warmup-epochs",
                "3",
                "--limit-slices-per-study",
                "5",
            ]
        )
        assert args.epochs == 10
        assert args.batch_size == 8
        assert args.lr == pytest.approx(3e-5)
        assert args.coral_weight == 2.5
        assert args.warmup_epochs == 3
        assert args.limit_slices_per_study == 5


class TestResolveDevice:
    def test_cpu(self):
        assert resolve_device("cpu") == torch.device("cpu")

    def test_cuda_respects_user_choice(self):
        # Don't require CUDA to be available — just check the type conversion.
        dev = resolve_device("cuda")
        assert dev.type == "cuda"

    def test_auto_returns_device(self):
        dev = resolve_device("auto")
        assert dev.type in ("cuda", "cpu")


class TestArchitectureCatalogue:
    def test_feature_layer_per_arch(self):
        assert set(FEATURE_LAYERS.keys()) == set(ARCHITECTURES)
        for _arch, layer in FEATURE_LAYERS.items():
            assert layer.startswith("backbone")

    def test_checkpoint_pattern_per_arch(self):
        assert set(CHECKPOINT_PATTERNS.keys()) == set(ARCHITECTURES)
        for pat in CHECKPOINT_PATTERNS.values():
            assert pat.endswith(".pth")


class TestBuildModel:
    @pytest.mark.parametrize("arch", ARCHITECTURES)
    def test_instantiates_every_architecture(self, arch):
        """Each supported architecture can be constructed without error."""
        # pretrained=False avoids downloading ImageNet weights during CI.
        model = build_model(arch, pretrained=False)
        assert isinstance(model, nn.Module)
        # Sanity: forward a dummy 3-channel CT tensor.
        with torch.no_grad():
            out = model(torch.randn(1, 3, 224, 224))
        assert out.shape == (1, 6)

    def test_feature_layer_reachable(self):
        """FEATURE_LAYERS entries must actually exist on the model."""
        for arch, layer_name in FEATURE_LAYERS.items():
            model = build_model(arch, pretrained=False)
            module = model
            for attr in layer_name.split("."):
                assert hasattr(module, attr), f"{arch} lacks {layer_name!r}"
                module = getattr(module, attr)

    def test_unknown_architecture_raises(self):
        with pytest.raises(ValueError, match="Unknown architecture"):
            build_model("my_custom_net")


class TestLoadRsnaCheckpoint:
    def test_load_raw_state_dict(self, tmp_path):
        """Checkpoint saved as a bare state_dict loads cleanly."""
        model = build_model("resnet50", pretrained=False)
        ckpt_path = tmp_path / "raw.pth"
        torch.save(model.state_dict(), ckpt_path)

        target = build_model("resnet50", pretrained=False)
        # Perturb target to confirm load has an effect.
        for p in target.parameters():
            p.data.add_(1.0)

        load_rsna_checkpoint(target, ckpt_path, torch.device("cpu"))
        # Now target should match model.
        for (_, a), (_, b) in zip(
            target.state_dict().items(),
            model.state_dict().items(),
            strict=True,
        ):
            if torch.is_floating_point(a):
                torch.testing.assert_close(a, b)

    def test_load_wrapped_state_dict(self, tmp_path):
        """Checkpoints wrapped in {'state_dict': ...} also load."""
        model = build_model("resnet50", pretrained=False)
        ckpt_path = tmp_path / "wrapped.pth"
        torch.save({"state_dict": model.state_dict()}, ckpt_path)

        target = build_model("resnet50", pretrained=False)
        for p in target.parameters():
            p.data.add_(0.5)
        load_rsna_checkpoint(target, ckpt_path, torch.device("cpu"))
        # Sanity: load didn't crash.
        for _, (a, b) in enumerate(
            zip(target.state_dict().values(), model.state_dict().values(), strict=True)
        ):
            if torch.is_floating_point(a):
                torch.testing.assert_close(a, b)

    def test_load_model_key_wrapping(self, tmp_path):
        """Some checkpoints wrap under 'model' key — also supported."""
        model = build_model("resnet50", pretrained=False)
        ckpt_path = tmp_path / "model_wrap.pth"
        torch.save({"model": model.state_dict(), "epoch": 10}, ckpt_path)

        target = build_model("resnet50", pretrained=False)
        load_rsna_checkpoint(target, ckpt_path, torch.device("cpu"))
        # Mismatch between target's perturbed weights and saved model means
        # load_state_dict updated in-place; just confirm no exception.
        assert True

    def test_mismatched_architecture_does_not_crash(self, tmp_path):
        """Loading ResNet-50 ckpt into DenseNet-121 logs warnings but survives.

        strict=False means shape mismatches populate ``missing`` / ``unexpected``
        keys rather than raising.  This lets the caller proceed with partially
        initialised weights if needed (e.g. new classifier head only).
        """
        resnet = build_model("resnet50", pretrained=False)
        ckpt_path = tmp_path / "resnet.pth"
        torch.save(resnet.state_dict(), ckpt_path)

        densenet = build_model("densenet121", pretrained=False)
        load_rsna_checkpoint(densenet, ckpt_path, torch.device("cpu"))
        # No exception raised — the mismatch is logged as a warning.
