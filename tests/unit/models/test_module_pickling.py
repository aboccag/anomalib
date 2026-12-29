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
from anomalib.models.image.winclip.torch_model import WinClipModel

_LOAD_AND_COMPARE = textwrap.dedent(
    """
    import sys
    import torch

    module = torch.load(sys.argv[1], weights_only=False)
    inputs, kwargs, expected = torch.load(sys.argv[2], weights_only=False)
    with torch.no_grad():
        actual = module(inputs, **kwargs)
    if hasattr(expected, "_asdict"):  # InferenceBatch
        expected, actual = expected._asdict(), actual._asdict()
        expected = {key: value for key, value in expected.items() if value is not None}
        actual = {key: value for key, value in actual.items() if value is not None}
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys(), (expected.keys(), actual.keys())
        pairs = [(expected[key], actual[key]) for key in expected]
    elif isinstance(expected, tuple):
        pairs = list(zip(expected, actual, strict=True))
    else:
        pairs = [(expected, actual)]
    for exp, act in pairs:
        # Two processes differ by the rounding of threaded CPU kernels (3e-8 seen); a lost state
        # moves the output by 1e-2 or more.
        assert exp.shape == act.shape and exp.dtype == act.dtype
        delta = (exp.float() - act.float()).abs().max().item()
        assert delta <= 1e-5, f"max abs delta {delta}"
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


def test_winclip_survives_pickling(tmp_path: Path) -> None:
    """WinCLIP must reload in a fresh process: no leftover hook, buffer lists restored.

    ``encode_image`` used to leave a forward hook (a local closure) registered on
    every call, which made ``torch.save`` fail; and the ``masks`` /
    ``_visual_embeddings`` buffer-list accessors were installed by ``__init__``
    only, so an unpickled model had no ``masks``. Few-shot, so the forward reads
    both buffer lists. Downloads the CLIP weights, as the other WinCLIP tests do.
    """
    torch.manual_seed(0)
    model = WinClipModel(class_name="item", reference_images=torch.rand(1, 3, 240, 240))
    inputs = torch.rand(1, 3, 240, 240)
    with torch.no_grad():
        model.eval()(inputs)
    assert not model.clip.visual.patch_dropout._forward_hooks  # noqa: SLF001
    _assert_fresh_process_reload_matches(model, inputs, tmp_path)
