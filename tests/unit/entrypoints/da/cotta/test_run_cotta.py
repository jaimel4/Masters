"""Unit tests for the CoTTA CLI entrypoint.

Exercises the pure-Python portions of ``run_cotta``: arg parsing, device
resolution, architecture selection, checkpoint loader wrapping, and the
``--skip-pretrained`` rejection guard.  End-to-end online adaptation
requires real DICOM data and is covered by the core adapter tests in
``tests/unit/ml/da/test_cotta.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Add project root so ``experiments`` package is importable.
# Path: tests/unit/entrypoints/da/cotta/test_run_cotta.py -> parents[5] = repo root.
_ROOT = Path(__file__).resolve().parents[5]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from experiments.da.coral.run_coral import (  # noqa: E402
    ARCHITECTURES,
    CHECKPOINT_PATTERNS,
    FEATURE_LAYERS,
    build_model,
    load_rsna_checkpoint,
    resolve_device,
)
from experiments.da.cotta.run_cotta import (  # noqa: E402
    build_arg_parser,
    main,
)

# ---------------------------------------------------------------------------
# Arg parser defaults and overrides
# ---------------------------------------------------------------------------


class TestArgParser:
    def test_defaults(self):
        args = build_arg_parser().parse_args([])
        assert args.architecture == "densenet121"
        assert args.batch_size == 16
        assert args.image_size == 224
        assert args.lr == pytest.approx(1e-3)
        assert args.epochs == 1
        assert args.restore_prob == pytest.approx(0.01)
        assert args.ema_alpha == pytest.approx(0.999)
        assert args.n_augmentations == 32
        assert args.smoke_test is False
        assert args.skip_pretrained is False
        assert args.platform == "auto"
        assert args.output_name == "cotta_default"
        assert args.seed == 42

    def test_smoke_test_flag(self):
        args = build_arg_parser().parse_args(["--smoke-test"])
        assert args.smoke_test is True

    def test_override_architecture(self):
        args = build_arg_parser().parse_args(["--architecture", "resnet50"])
        assert args.architecture == "resnet50"

    def test_reject_unknown_architecture(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--architecture", "vgg16"])

    def test_platform_override(self):
        args = build_arg_parser().parse_args(["--platform", "chpc"])
        assert args.platform == "chpc"

    def test_reject_unknown_platform(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--platform", "azure"])

    def test_numeric_parsing(self):
        args = build_arg_parser().parse_args(
            [
                "--batch-size",
                "32",
                "--lr",
                "5e-4",
                "--epochs",
                "3",
                "--restore-prob",
                "0.05",
                "--ema-alpha",
                "0.99",
                "--n-augmentations",
                "8",
                "--limit-slices-per-study",
                "10",
                "--seed",
                "123",
                "--image-size",
                "256",
            ]
        )
        assert args.batch_size == 32
        assert args.lr == pytest.approx(5e-4)
        assert args.epochs == 3
        assert args.restore_prob == pytest.approx(0.05)
        assert args.ema_alpha == pytest.approx(0.99)
        assert args.n_augmentations == 8
        assert args.limit_slices_per_study == 10
        assert args.seed == 123
        assert args.image_size == 256

    def test_skip_pretrained_flag_parses(self):
        """The flag must be parseable (even though main() rejects it)."""
        args = build_arg_parser().parse_args(["--skip-pretrained"])
        assert args.skip_pretrained is True

    def test_output_name_override(self):
        args = build_arg_parser().parse_args(["--output-name", "cotta_v2_test"])
        assert args.output_name == "cotta_v2_test"

    def test_device_choices(self):
        for dev in ("cpu", "cuda", "auto"):
            args = build_arg_parser().parse_args(["--device", dev])
            assert args.device == dev


# ---------------------------------------------------------------------------
# --skip-pretrained must be rejected by main()
# ---------------------------------------------------------------------------


class TestSkipPretrainedRejected:
    def test_main_rejects_skip_pretrained(self):
        """main() must return non-zero when --skip-pretrained is set.

        CoTTA is undefined without a source checkpoint: stochastic restoration
        requires a frozen source snapshot to reset toward.  Without one, the
        forgetting-prevention mechanism has no reference and CoTTA degrades to
        uncontrolled full-parameter TENT.
        """
        result = main(["--skip-pretrained", "--smoke-test"])
        assert result != 0, (
            "main() must return a non-zero exit code when --skip-pretrained is "
            "set; CoTTA requires a pre-trained source checkpoint for stochastic "
            "restoration."
        )


# ---------------------------------------------------------------------------
# resolve_device (reused from coral)
# ---------------------------------------------------------------------------


class TestResolveDevice:
    def test_cpu(self):
        assert resolve_device("cpu") == torch.device("cpu")

    def test_cuda_respects_user_choice(self):
        dev = resolve_device("cuda")
        assert dev.type == "cuda"

    def test_auto_returns_device(self):
        dev = resolve_device("auto")
        assert dev.type in ("cuda", "cpu")


# ---------------------------------------------------------------------------
# Architecture catalogue
# ---------------------------------------------------------------------------


class TestArchitectureCatalogue:
    def test_feature_layer_per_arch(self):
        assert set(FEATURE_LAYERS.keys()) == set(ARCHITECTURES)
        for layer in FEATURE_LAYERS.values():
            assert layer.startswith("backbone")

    def test_checkpoint_pattern_per_arch(self):
        assert set(CHECKPOINT_PATTERNS.keys()) == set(ARCHITECTURES)
        for pat in CHECKPOINT_PATTERNS.values():
            assert pat.endswith(".pth")

    def test_all_architectures_have_bn(self):
        """Every supported architecture must have BN layers for CoTTA to work."""
        for arch in ARCHITECTURES:
            model = build_model(arch, pretrained=False)
            bn_layers = [
                m
                for m in model.modules()
                if isinstance(m, nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d)
            ]
            assert len(bn_layers) > 0, (
                f"Architecture {arch!r} has no BatchNorm layers.  "
                "CoTTA adapts all parameters including BN and requires at "
                "least one BN layer to be meaningful."
            )


# ---------------------------------------------------------------------------
# build_model (reused from coral)
# ---------------------------------------------------------------------------


class TestBuildModel:
    @pytest.mark.parametrize("arch", ARCHITECTURES)
    def test_instantiates_every_architecture(self, arch):
        model = build_model(arch, pretrained=False)
        assert isinstance(model, nn.Module)
        with torch.no_grad():
            out = model(torch.randn(1, 3, 224, 224))
        assert out.shape == (1, 6)

    def test_feature_layer_reachable(self):
        for arch, layer_name in FEATURE_LAYERS.items():
            model = build_model(arch, pretrained=False)
            module = model
            for attr in layer_name.split("."):
                assert hasattr(module, attr), f"{arch} lacks feature layer {layer_name!r}"
                module = getattr(module, attr)

    def test_unknown_architecture_raises(self):
        with pytest.raises(ValueError, match="Unknown architecture"):
            build_model("my_custom_net")


# ---------------------------------------------------------------------------
# load_rsna_checkpoint (reused from coral)
# ---------------------------------------------------------------------------


class TestLoadRsnaCheckpoint:
    def test_load_raw_state_dict(self, tmp_path):
        model = build_model("resnet50", pretrained=False)
        ckpt_path = tmp_path / "raw.pth"
        torch.save(model.state_dict(), ckpt_path)

        target = build_model("resnet50", pretrained=False)
        for p in target.parameters():
            p.data.add_(1.0)
        load_rsna_checkpoint(target, ckpt_path, torch.device("cpu"))

        for (_, a), (_, b) in zip(
            target.state_dict().items(),
            model.state_dict().items(),
            strict=True,
        ):
            if torch.is_floating_point(a):
                torch.testing.assert_close(a, b)

    def test_load_wrapped_state_dict(self, tmp_path):
        model = build_model("resnet50", pretrained=False)
        ckpt_path = tmp_path / "wrapped.pth"
        torch.save({"model": model.state_dict()}, ckpt_path)

        target = build_model("resnet50", pretrained=False)
        for p in target.parameters():
            p.data.add_(0.5)
        load_rsna_checkpoint(target, ckpt_path, torch.device("cpu"))

        for _, (a, b) in enumerate(
            zip(target.state_dict().values(), model.state_dict().values(), strict=True)
        ):
            if torch.is_floating_point(a):
                torch.testing.assert_close(a, b)

    def test_mismatched_architecture_does_not_crash(self, tmp_path):
        resnet = build_model("resnet50", pretrained=False)
        ckpt_path = tmp_path / "resnet.pth"
        torch.save(resnet.state_dict(), ckpt_path)
        densenet = build_model("densenet121", pretrained=False)
        load_rsna_checkpoint(densenet, ckpt_path, torch.device("cpu"))
        assert True
