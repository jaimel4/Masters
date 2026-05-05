"""Unit tests for the DANN CLI entrypoint.

Exercises the pure-Python portions of ``run_dann``: arg parsing, device
resolution, architecture selection, checkpoint loader wrapping, and domain
classifier construction.  End-to-end training requires real DICOM data and is
covered by the core trainer tests in ``tests/unit/ml/da/test_dann.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Add project root so ``experiments`` package is importable.
# Path: tests/unit/entrypoints/da/dann/test_run_dann.py -> parents[5] = repo root.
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
from experiments.da.dann.run_dann import (  # noqa: E402
    FEATURE_DIMS,
    build_arg_parser,
    build_domain_classifier,
)

# ---------------------------------------------------------------------------
# Arg parser
# ---------------------------------------------------------------------------


class TestArgParser:
    def test_defaults(self):
        args = build_arg_parser().parse_args([])
        assert args.architecture == "densenet121"
        assert args.epochs == 5
        assert args.batch_size == 16
        assert args.lambda_max == pytest.approx(1.0)
        assert args.warmup_epochs == 2
        assert args.domain_hidden_dim == 256
        assert args.domain_dropout == pytest.approx(0.5)
        assert args.gamma == pytest.approx(10.0)
        assert args.smoke_test is False
        assert args.skip_pretrained is False
        assert args.platform == "auto"
        assert args.output_name == "dann_default"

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
                "--lambda-max",
                "0.75",
                "--warmup-epochs",
                "3",
                "--domain-hidden-dim",
                "128",
                "--domain-dropout",
                "0.3",
                "--gamma",
                "5.0",
                "--limit-slices-per-study",
                "10",
            ]
        )
        assert args.epochs == 10
        assert args.batch_size == 8
        assert args.lr == pytest.approx(3e-5)
        assert args.lambda_max == pytest.approx(0.75)
        assert args.warmup_epochs == 3
        assert args.domain_hidden_dim == 128
        assert args.domain_dropout == pytest.approx(0.3)
        assert args.gamma == pytest.approx(5.0)
        assert args.limit_slices_per_study == 10

    def test_skip_pretrained_flag(self):
        args = build_arg_parser().parse_args(["--skip-pretrained"])
        assert args.skip_pretrained is True

    def test_output_name_override(self):
        args = build_arg_parser().parse_args(["--output-name", "dann_v2_test"])
        assert args.output_name == "dann_v2_test"

    def test_device_choices(self):
        for dev in ("cpu", "cuda", "auto"):
            args = build_arg_parser().parse_args(["--device", dev])
            assert args.device == dev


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
# Architecture catalogue (reused from coral)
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

    def test_feature_dims_per_arch(self):
        """Each architecture must have a registered feature dimension."""
        assert set(FEATURE_DIMS.keys()) == set(ARCHITECTURES)
        for dim in FEATURE_DIMS.values():
            assert isinstance(dim, int)
            assert dim > 0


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
                assert hasattr(module, attr), f"{arch} lacks {layer_name!r}"
                module = getattr(module, attr)

    def test_unknown_architecture_raises(self):
        with pytest.raises(ValueError, match="Unknown architecture"):
            build_model("my_custom_net")


# ---------------------------------------------------------------------------
# build_domain_classifier
# ---------------------------------------------------------------------------


class TestBuildDomainClassifier:
    @pytest.mark.parametrize("arch", ARCHITECTURES)
    def test_instantiates_for_every_architecture(self, arch):
        from stroke_engine.ml.da.dann import DomainClassifier  # noqa: PLC0415

        dc = build_domain_classifier(arch, hidden_dim=64, dropout=0.0)
        assert isinstance(dc, DomainClassifier)

    @pytest.mark.parametrize("arch", ARCHITECTURES)
    def test_output_shape_matches_arch(self, arch):
        """Domain classifier output is (N, 1) for any supported backbone."""
        dc = build_domain_classifier(arch, hidden_dim=32, dropout=0.0)
        in_features = FEATURE_DIMS[arch]
        x = torch.randn(4, in_features)
        with torch.no_grad():
            out = dc(x)
        assert out.shape == (4, 1)

    def test_hidden_dim_override(self):
        dc = build_domain_classifier("resnet50", hidden_dim=512, dropout=0.0)
        # Check the first Linear layer has the right output size.
        first_linear = dc.net[0]
        assert first_linear.out_features == 512

    def test_dropout_override(self):
        dc = build_domain_classifier("densenet121", hidden_dim=128, dropout=0.2)
        # Dropout modules exist in the network.
        dropout_layers = [m for m in dc.net if isinstance(m, nn.Dropout)]
        assert len(dropout_layers) > 0
        for dl in dropout_layers:
            assert dl.p == pytest.approx(0.2)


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
        torch.save({"state_dict": model.state_dict()}, ckpt_path)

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
