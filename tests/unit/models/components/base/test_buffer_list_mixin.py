# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for BufferListMixin module."""

import importlib
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from anomalib.models.components.base.buffer_list import BufferListMixin


def tensor_lists_are_equal(tensor_list1: list[torch.Tensor], tensor_list2: list[torch.Tensor]) -> None:
    """Check if two lists of tensors are equal."""
    if len(tensor_list1) != len(tensor_list2):
        return False
    return all((tensor1 == tensor2).all() for tensor1, tensor2 in zip(tensor_list1, tensor_list2, strict=True))


class BufferListModule(BufferListMixin):
    """Dummy module that uses the BufferListMixin to register a list of tensors as buffers."""

    def __init__(self) -> None:
        super().__init__()
        tensor_list = [torch.empty(3) for _ in range(3)]
        self.register_buffer_list("tensor_list", tensor_list)
        self.register_buffer_list("non_persistent_tensor_list", tensor_list, persistent=False)


@pytest.fixture()
def module() -> BufferListModule:
    """Fixture that returns a BufferListModule object."""
    return BufferListModule()


class TestBufferListMixin:
    """Test the BufferListMixin module."""

    @staticmethod
    def test_get_buffer_list(module: BufferListModule) -> None:
        """Test retrieving the tensor_list."""
        assert isinstance(module.tensor_list, list)
        assert all(isinstance(tensor, torch.Tensor) for tensor in module.tensor_list)

    @staticmethod
    def test_set_buffer_list(module: BufferListModule) -> None:
        """Test setting/updating the tensor_list."""
        tensor_list = [torch.rand(3) for _ in range(3)]
        module.tensor_list = tensor_list
        assert tensor_lists_are_equal(module.tensor_list, tensor_list)

    @staticmethod
    @pytest.mark.gpu
    def test_buffer_list_device_placement(module: BufferListModule) -> None:
        """Test if the device of the buffer list is updated with the module.

        Note: This test will only run on a GPU-enabled device.
        """
        module.cuda()
        assert all(tensor.is_cuda for tensor in module.tensor_list)
        module.cpu()
        assert all(tensor.is_cpu for tensor in module.tensor_list)

    @staticmethod
    def test_persistent_buffer_list(module: BufferListModule) -> None:
        """Test if the buffer_list is persistent when re-loading the state dict."""
        # create a module, assign the buffer list and get the state dict
        module = BufferListModule()
        tensor_list = [torch.rand(3) for _ in range(3)]
        module.tensor_list = tensor_list
        state_dict = module.state_dict()
        # create a new module and load the state dict
        module = BufferListModule()
        module.load_state_dict(state_dict)
        # assert that the previously set buffer list has been restored
        assert tensor_lists_are_equal(module.tensor_list, tensor_list)

    @staticmethod
    def test_non_persistent_buffer_list(module: BufferListModule) -> None:
        """Test if the buffer_list is persistent when re-loading the state dict."""
        # create a module, assign the buffer list and get the state dict
        module = BufferListModule()
        tensor_list = [torch.rand(3) for _ in range(3)]
        module.non_persistent_tensor_list = tensor_list
        state_dict = module.state_dict()
        # create a new module and load the state dict
        module = BufferListModule()
        module.load_state_dict(state_dict)
        # assert that the previously set buffer list has not been restored
        assert not tensor_lists_are_equal(module.non_persistent_tensor_list, tensor_list)


class SizedBufferListModule(BufferListMixin):
    """Dummy module whose buffer-list length is chosen per instance."""

    def __init__(self, length: int) -> None:
        super().__init__()
        self.register_buffer_list("sized_list", [torch.full((2,), float(i)) for i in range(length)])


# Pickles reference their class by module path, so the fresh-process test
# defines its module in a standalone file rather than in this test module.
_SIZED_MODULE_SOURCE = textwrap.dedent(
    """
    import torch

    from anomalib.models.components.base.buffer_list import BufferListMixin


    class SizedModule(BufferListMixin):
        def __init__(self, length: int) -> None:
            super().__init__()
            self.register_buffer_list("sized_list", [torch.full((2,), float(i)) for i in range(length)])
    """,
)

_LOAD_TWO_AND_CHECK = textwrap.dedent(
    """
    import sys

    import torch

    sys.path.insert(0, sys.argv[1])
    first = torch.load(sys.argv[2], weights_only=False)
    second = torch.load(sys.argv[3], weights_only=False)
    assert len(first.sized_list) == 3, len(first.sized_list)
    assert len(second.sized_list) == 1, len(second.sized_list)
    assert [tensor[0].item() for tensor in first.sized_list] == [0.0, 1.0, 2.0]
    """,
)


class TestBufferListLengthPerInstance:
    """Each instance keeps its own buffer-list length.

    The accessor is a descriptor on the shared ``BufferListMixin`` class, so a
    length stored only on the descriptor would be decided by whichever module
    registered the list last (e.g. two WinCLIP models with different ``scales``
    loaded in one process).
    """

    @staticmethod
    def test_instances_with_different_lengths_coexist() -> None:
        """Building a shorter module must not truncate an existing longer one."""
        first = SizedBufferListModule(3)
        second = SizedBufferListModule(1)
        assert len(first.sized_list) == 3
        assert len(second.sized_list) == 1
        assert sorted(first.state_dict()) == ["_sized_list_0", "_sized_list_1", "_sized_list_2"]

    @staticmethod
    def test_instances_with_different_lengths_survive_fresh_process_reload(tmp_path: Path) -> None:
        """Loading a long then a short pickle in one fresh process keeps both lengths."""
        (tmp_path / "sized_module.py").write_text(_SIZED_MODULE_SOURCE)
        sys.path.insert(0, str(tmp_path))
        try:
            sized_module = importlib.import_module("sized_module")
            torch.save(sized_module.SizedModule(3), tmp_path / "first.pt")
            torch.save(sized_module.SizedModule(1), tmp_path / "second.pt")
        finally:
            sys.path.remove(str(tmp_path))
            sys.modules.pop("sized_module", None)
        result = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-c",
                _LOAD_TWO_AND_CHECK,
                str(tmp_path),
                str(tmp_path / "first.pt"),
                str(tmp_path / "second.pt"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
