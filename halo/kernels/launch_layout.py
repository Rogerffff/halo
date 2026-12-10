"""The operand layouts Halo's Triton kernels read: rows of unit column stride, or one contiguous run at a
16-byte-aligned address, each a view where the tensor already has that layout and a copy where it does not."""

import torch

# Triton specializes a pointer argument on this alignment.
_ALIGNMENT = 16


def as_rows(t: torch.Tensor) -> torch.Tensor:
    """``[rows, width]`` with unit column stride, a view where the layout allows."""
    return (t if t.stride(-1) == 1 else t.contiguous()).reshape(-1, t.shape[-1])


def aligned_contiguous(t: torch.Tensor) -> torch.Tensor:
    """``t`` contiguous at an aligned address, ``t`` itself where it already is. A kernel handed only such pointers
    runs the binary its warm-up compiled for aligned ones."""
    if t.is_contiguous() and t.data_ptr() % _ALIGNMENT == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)
