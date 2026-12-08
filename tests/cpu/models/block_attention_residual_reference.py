"""References of the block attention residual: the eager form Inkling 2's patched residual runs, at fp32 (the matmul
form whose backward the kernel replaces) or fp64 (the oracle), and the closed form the backward kernel of
``halo/kernels/block_attention_residual.py`` computes, with its backward written out for ``gradcheck``."""

import torch
from torch.autograd.function import once_differentiable


def eager_attention_residual(
    blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """``[..., q, H]`` in ``dtype``: the matmul form of ``_block_attention_residual_forward`` and upstream's unweighted
    RMS norm, op for op, at fp32; at fp64 on fp64 leaves, the oracle."""
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).to(dtype)
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    weights = (normed @ query.to(dtype).T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def _weights(sources: torch.Tensor, query: torch.Tensor, eps: float):
    """Per token: ``rstd`` ``[..., n]``, ``dots = x @ query.T`` and the softmax across the sources, ``[..., n, q]``."""
    rstd = torch.rsqrt(sources.square().mean(-1) + eps)
    dots = sources @ query.T
    scale = sources.shape[-1] ** -0.5
    return rstd, dots, (dots * (scale * rstd).unsqueeze(-1)).softmax(dim=-2)


class ClosedFormAttentionResidual(torch.autograd.Function):
    """The closed form in fp64: ``out_k = sum_j w_jk r_j x_j`` with ``w = softmax_j(r_j x_j . q_k / sqrt(H))``, its
    backward written out as the kernel computes it, no autograd inside."""

    @staticmethod
    def forward(ctx, blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float) -> torch.Tensor:
        sources = torch.cat([blocks.double(), partial.double().unsqueeze(-2)], dim=-2)
        query64 = query.double()
        rstd, _, weights = _weights(sources, query64, eps)
        ctx.save_for_backward(sources, query64)
        ctx.eps = eps
        ctx.dtypes = (blocks.dtype, partial.dtype, query.dtype)
        return (weights * rstd.unsqueeze(-1)).transpose(-1, -2) @ sources

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        sources, query = ctx.saved_tensors
        block_dtype, partial_dtype, query_dtype = ctx.dtypes
        width = sources.shape[-1]
        scale = width**-0.5
        grad = grad_out.double()
        rstd, dots, weights = _weights(sources, query, ctx.eps)
        grad_dots = sources @ grad.transpose(-1, -2)
        weight_grads = rstd.unsqueeze(-1) * grad_dots
        logit_grads = weights * (weight_grads - (weights * weight_grads).sum(-2, keepdim=True))
        norm_term = rstd**3 / width * ((weights * grad_dots).sum(-1) + scale * (logit_grads * dots).sum(-1))
        query_mix = logit_grads * (scale * rstd).unsqueeze(-1)
        dsources = (weights * rstd.unsqueeze(-1)) @ grad + query_mix @ query - norm_term.unsqueeze(-1) * sources
        dquery = (query_mix.transpose(-1, -2) @ sources).reshape(-1, *query.shape).sum(0)
        return (
            dsources[..., :-1, :].to(block_dtype),
            dsources[..., -1, :].to(partial_dtype),
            dquery.to(query_dtype),
            None,
        )


def closed_form_attention_residual(
    blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., q, H]`` fp64 for ``[..., m, H]`` ``blocks``, ``[..., H]`` ``partial`` and a ``[q, H]`` ``query``."""
    return ClosedFormAttentionResidual.apply(blocks, partial, query, eps)
