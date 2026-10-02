# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Test that whole-module ``torch.save``/``torch.load`` reproduces the model in a fresh process.

The TORCH export (``model.pt``) pickles the whole module and ``TorchInferencer``
loads it, usually in another process. Unpickling does not run ``__init__``, so
any state an ``__init__`` sets outside the module itself is lost there. These
tests load the module in a *fresh* interpreter, since an in-process reload would
inherit the state from the original construction and hide the bug.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import torch

from anomalib.models.components.feature_extractors import TimmFeatureExtractor
from anomalib.models.image.general_ad.torch_model import ViTFeatureExtractor

_LOAD_AND_COMPARE = textwrap.dedent(
    """
    import sys
    import torch

    module = torch.load(sys.argv[1], weights_only=False)
    inputs, kwargs, expected = torch.load(sys.argv[2])
    with torch.no_grad():
        actual = module(inputs, **kwargs)
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys(), (expected.keys(), actual.keys())
        pairs = [(expected[key], actual[key]) for key in expected]
    elif isinstance(expected, tuple):
        pairs = list(zip(expected, actual, strict=True))
    else:
        pairs = [(expected, actual)]
    for exp, act in pairs:
        delta = (exp - act).abs().max().item()
        assert torch.equal(exp, act), f"max abs delta {delta}"
    """,
)


def _assert_fresh_process_reload_matches(
    module: torch.nn.Module,
    inputs: torch.Tensor,
    tmp_path: Path,
    **kwargs: bool,
) -> None:
    module.eval()
    with torch.no_grad():
        expected = module(inputs, **kwargs)
    torch.save(module, tmp_path / "module.pt")
    torch.save((inputs, kwargs, expected), tmp_path / "io.pt")
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _LOAD_AND_COMPARE, str(tmp_path / "module.pt"), str(tmp_path / "io.pt")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_timm_vit_feature_extractor_survives_pickling(tmp_path: Path) -> None:
    """The ViT path must keep resampling the pos-embed without antialias after a reload.

    224 -> 160 makes timm resample the 14x14 positional embedding down to 10x10,
    the case where antialias changes the result.
    """
    torch.manual_seed(0)
    extractor = TimmFeatureExtractor(
        backbone="vit_tiny_patch16_224",
        layers=["blocks.1"],
        pre_trained=False,
    )
    inputs = torch.rand(1, 3, 160, 160)
    _assert_fresh_process_reload_matches(extractor, inputs, tmp_path)


def test_general_ad_vit_feature_extractor_survives_pickling(tmp_path: Path) -> None:
    """The attention-map hook GeneralAD installs must survive pickling."""
    torch.manual_seed(0)
    extractor = ViTFeatureExtractor(
        backbone="vit_tiny_patch16_224",
        layers=[1, 2],
        image_size=(64, 64),
        pre_trained=False,
    )

    inputs = torch.rand(1, 3, 64, 64)
    _assert_fresh_process_reload_matches(extractor, inputs, tmp_path, output_attn=True)
