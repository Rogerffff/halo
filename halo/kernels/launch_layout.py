"""The operand layouts Halo's Triton kernels read: rows of unit column stride, each a view where the tensor already
has that layout and a copy where it does not."""

import torch


def as_rows(t: torch.Tensor) -> torch.Tensor:
    """``[rows, width]`` with unit column stride, a view where the layout allows."""
    return (t if t.stride(-1) == 1 else t.contiguous()).reshape(-1, t.shape[-1])
