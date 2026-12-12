"""Upstream's unweighted RMS norm, ``x * rsqrt(mean(x^2) + eps)``, as the row reductions its forward and eager
autograd's backward run, in torch's own ops on the tensors autograd reduces: the row factor, and the gradient autograd
hands each element of a row's square. The kernels that run the norm's elementwise steps take both from here."""

from __future__ import annotations

import torch


def rstd_of_squares(squares: torch.Tensor, eps: float) -> torch.Tensor:
    """:func:`row_rstd` from the squares on: ``rsqrt(mean(squares) + eps)`` with a kept row axis, for ``squares`` of
    the values, shape and strides ``x.square()`` gives."""
    return torch.rsqrt(squares.mean(-1, keepdim=True) + eps)


def row_rstd(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``rsqrt(mean(x^2) + eps)`` with a kept row axis, through upstream's unweighted RMS norm's own ops on ``x`` as
    given, so the reduction adds in the order the eager norm's does."""
    return rstd_of_squares(x.square(), eps)


def square_gradient(products: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    """The gradient eager autograd hands each element of a row's ``x.square()``, one value per row: ``sum_to``'s row
    sum of ``MulBackward0``'s ``grad * x``, then ``RsqrtBackward0``'s ``-0.5 * g * r.pow(3)`` and ``MeanBackward1``'s
    ``/ H`` (``AddBackward1`` passes it unchanged), as torch's own ops on the shapes autograd gives them."""
    return products.sum(-1, keepdim=True).mul(-0.5).mul(rstd.pow(3)).div(products.shape[-1])
