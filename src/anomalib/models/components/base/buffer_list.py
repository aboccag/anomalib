# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Buffer List Mixin.

This mixin allows registering a list of tensors as buffers in a PyTorch module.

Example:
    >>> # Create a module that uses the buffer list mixin
    >>> class MyModule(BufferListMixin, nn.Module):
    ...     def __init__(self):
    ...         super().__init__()
    ...         tensor_list = [torch.ones(3) * i for i in range(3)]
    ...         self.register_buffer_list("my_buffer_list", tensor_list)
    ...
    >>> # Initialize the module
    >>> module = MyModule()
    ...
    >>> # The buffer list can be accessed as a regular attribute
    >>> module.my_buffer_list
    [
        tensor([0., 0., 0.]),
        tensor([1., 1., 1.]),
        tensor([2., 2., 2.])
    ]
    ...
    >>> # Update the buffer list with new tensors
    >>> new_tensor_list = [torch.ones(3) * i + 10 for i in range(3)]
    >>> module.register_buffer_list("my_buffer_list", new_tensor_list)
    >>> module.my_buffer_list
    [
        tensor([10., 10., 10.]),
        tensor([11., 11., 11.]),
        tensor([12., 12., 12.])
    ]
    ...
    >>> # Move to GPU - device placement is handled automatically
    >>> module.cuda()
    >>> module.my_buffer_list
    [
        tensor([10., 10., 10.], device='cuda:0'),
        tensor([11., 11., 11.], device='cuda:0'),
        tensor([12., 12., 12.], device='cuda:0')
    ]
"""

import torch
from torch import nn


class BufferListMixin(nn.Module):
    """Mixin class that enables registering lists of tensors as module buffers.

    This mixin extends PyTorch modules to support registering lists of tensors as
    buffers, which are automatically handled during device placement and state
    dict operations.
    """

    def register_buffer_list(
        self,
        name: str,
        values: list[torch.Tensor],
        persistent: bool = True,
        **kwargs,
    ) -> None:
        """Register a list of tensors as buffers in a PyTorch module.

        Each tensor is registered as a buffer with the name ``_name_i`` where ``i``
        is the index of the tensor in the list. The list can be accessed and
        updated using the original ``name``.

        Args:
            name (str):
                Name of the buffer list.
            values (list[torch.Tensor]):
                List of tensors to register as buffers.
            persistent (bool, optional):
                Whether the buffers should be saved as part of the module
                state_dict. Defaults to ``True``.
            **kwargs:
                Additional keyword arguments to pass to
                ``torch.nn.Module.register_buffer``.
        """
        for i, value in enumerate(values):
            self.register_buffer(f"_{name}_{i}", value, persistent=persistent, **kwargs)

        setattr(BufferListMixin, name, BufferListDescriptor(name, len(values)))
        # Recorded on the instance so ``__setstate__`` can reinstall the accessor.
        self.__dict__.setdefault("_buffer_list_lengths", {})[name] = len(values)

    def __setstate__(self, state: dict) -> None:
        """Restore the module and reinstall its buffer-list accessors.

        ``register_buffer_list`` installs each accessor on the class, typically
        from ``__init__``. Unpickling (``torch.load`` of a whole module, e.g.
        the TORCH export read by ``TorchInferencer``) does not run ``__init__``,
        so in a fresh process the buffers are restored but ``module.<name>``
        does not exist.
        """
        super().__setstate__(state)
        for name, length in self.__dict__.get("_buffer_list_lengths", {}).items():
            setattr(BufferListMixin, name, BufferListDescriptor(name, length))


class BufferListDescriptor:
    """Descriptor class for managing lists of buffer tensors.

    This descriptor provides the functionality to access and modify lists of
    tensors that are registered as buffers in a PyTorch module.

    Args:
        name (str):
            Name of the buffer list.
        length (int):
            Length of the buffer list.
    """

    def __init__(self, name: str, length: int) -> None:
        self.name = name
        self.length = length

    def _length(self, instance: object) -> int:
        """Return the list length registered on ``instance``.

        The descriptor lives on the shared ``BufferListMixin`` class, so one
        descriptor serves every instance: the length must come from the
        instance, or the last module to register ``name`` would decide it for
        all of them. Falls back to ``self.length`` for instances that predate
        the per-instance record (e.g. modules pickled before it existed).
        """
        return vars(instance).get("_buffer_list_lengths", {}).get(self.name, self.length)

    def __get__(
        self,
        instance: object,
        object_type: type | None = None,
    ) -> "list[torch.Tensor] | BufferListDescriptor":
        """Get the list of tensors.

        Retrieves the list of tensors stored as individual buffers with names
        ``_name_i`` where ``i`` is the index.

        Args:
            instance (object):
                Instance of the class.
            object_type (type | None, optional):
                Type of the class. Defaults to ``None``.

        Returns:
            list[torch.Tensor] | BufferListDescriptor:
                List of tensor buffers, or the descriptor itself when accessed
                on the class.
        """
        del object_type
        if instance is None:
            return self
        return [getattr(instance, f"_{self.name}_{i}") for i in range(self._length(instance))]

    def __set__(self, instance: object, values: list[torch.Tensor]) -> None:
        """Set the list of tensors.

        Updates the individual buffer attributes with new tensor values.

        Args:
            instance (object):
                Instance of the class.
            values (list[torch.Tensor]):
                List of tensors to set as buffers.
        """
        for i, value in enumerate(values):
            setattr(instance, f"_{self.name}_{i}", value)
