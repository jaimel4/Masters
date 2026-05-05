"""Unit tests for the SHOT CLI entrypoint.

Exercises the pure-Python portions of ``run_shot``: arg parsing, device
resolution, architecture selection, checkpoint loader wrapping, and the
``--skip-pretrained`` rejection guard.  End-to-end adaptation training
requires real DICOM data and is covered by the core trainer tests in
``tests/unit/ml/da/test_shot.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Add project root so ``experiments`` package is importable.
# Path: tests/unit/entrypoints/da/shot/test_run_shot.py -> parents[5] = repo root.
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
from experiments.da.shot.run_shot import (  # noqa: E402
    CLASSIFIER_HEAD_NAMES,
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
        assert args.epochs == 5
        assert args.batch_size == 16
        assert args.im_weight == pytest.approx(1.0)
        assert args.pseudo_weight == pytest.approx(0.3)
        assert args.refresh_pseudo_every == 1
        assert args.warmup_epochs == 0
        assert args.smoke_test is False
        assert args.skip_pretrained is False
        assert args.platform == "auto"
        assert args.output_name == "shot_default"
        assert args.seed == 42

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
                "15",
                "--batch-size",
                "8",
                "--lr",
                "5e-5",
                "--im-weight",
                "2.0",
                "--pseudo-weight",
                "0.5",
                "--refresh-pseudo-every",
                "3",
                "--warmup-epochs",
                "2",
                "--limit-slices-per-study",
                "20",
                "--seed",
                "123",
            ]
        )
        assert args.epochs == 15
        assert args.batch_size == 8
        assert args.lr == pytest.approx(5e-5)
        assert args.im_weight == pytest.approx(2.0)
        assert args.pseudo_weight == pytest.approx(0.5)
        assert args.refresh_pseudo_every == 3
        assert args.warmup_epochs == 2
        assert args.limit_slices_per_study == 20
        assert args.seed == 123

    def test_skip_pretrained_flag_parses(self):
        """The flag must be parseable (even though main() rejects it)."""
        args = build_arg_parser().parse_args(["--skip-pretrained"])
        assert args.skip_pretrained is True

    def test_output_name_override(self):
        args = build_arg_parser().parse_args(["--output-name", "shot_v3_test"])
        assert args.output_name == "shot_v3_test"

    def test_device_choices(self):
        for dev in ("cpu", "cuda", "auto"):
            args = build_arg_parser().parse_args(["--device", dev])
            assert args.device == dev

    def test_reject_unknown_platform(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["--platform", "gcloud"])


# ---------------------------------------------------------------------------
# --skip-pretrained must be rejected by main()
# ---------------------------------------------------------------------------


class TestSkipPretrainedRejected:
    def test_main_rejects_skip_pretrained(self):
        """main() must return non-zero when --skip-pretrained is set.

        SHOT is undefined without a source checkpoint.  This is the
        correctness guarantee for POPIA-compliant deployment: the caller must
        always supply a trained source model; SHOT cannot bootstrap from scratch.
        """
        result = main(["--skip-pretrained", "--smoke-test"])
        assert result != 0, (
            "main() must return a non-zero exit code when --skip-pretrained is set; "
            "SHOT requires a pre-trained source checkpoint."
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

    def test_classifier_head_names_per_arch(self):
        """Every architecture must have a registered classifier head name."""
        assert set(CLASSIFIER_HEAD_NAMES.keys()) == set(ARCHITECTURES)
        for name in CLASSIFIER_HEAD_NAMES.values():
            assert isinstance(name, str)
            assert len(name) > 0

    def test_classifier_head_reachable_on_model(self):
        """Each classifier head name must be reachable as a dotted path."""
        for arch, head_name in CLASSIFIER_HEAD_NAMES.items():
            model = build_model(arch, pretrained=False)
            module = model
            for attr in head_name.split("."):
                assert hasattr(module, attr), (
                    f"{arch}: classifier head path {head_name!r} not reachable "
                    f"(failed at {attr!r})"
                )
                module = getattr(module, attr)
            assert isinstance(module, nn.Module)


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
