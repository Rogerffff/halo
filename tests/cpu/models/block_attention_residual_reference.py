"""References of the block attention residual: the eager form Inkling 2's patched residual runs, at fp32 (the matmul
form) or fp64 (the oracle), each launch of ``halo/kernels/block_attention_residual.py`` as torch ops (its ordered
matmul among them), which the CPU tests run in its place and the GPU tests hold it to bit for bit, and the count of an
Inkling-2-Mini step's residual backwards."""

import torch

from halo.kernels.block_attention_residual import OuterProductFactors, SplitSources


def eager_attention_residual(
    blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """``[..., q, H]`` in ``dtype``: the matmul form of ``_block_attention_residual_forward`` and upstream's unweighted
    RMS norm, op for op, at fp32; at fp64 on fp64 leaves, the oracle."""
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).to(dtype)
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    weights = (normed @ query.to(dtype).T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def outer_normed_gradient(factors: OuterProductFactors, shape: torch.Size) -> torch.Tensor:
    """A lone query's normalized-source gradient at ``[..., n, H]`` ``shape`` from its factors: each outer product
    rounded once with any zero made +0, the rounding of cuBLAS's K=1 kernels on Hopper, then their sum."""
    weights, grad_rows, logit_grads, query = factors
    n_sources, width = shape[-2:]
    tokens = grad_rows.numel() // width
    from_output = weights.reshape(tokens, n_sources, 1) * grad_rows.reshape(tokens, 1, width) + 0.0
    from_logits = logit_grads.reshape(tokens, n_sources, 1) * query.reshape(1, 1, width) + 0.0
    return (from_output + from_logits).view(shape)


def stacked_sources(sources) -> torch.Tensor:
    """The fp32 stack itself, or the one ``SplitSources`` stand for, as the stacked path builds it."""
    if isinstance(sources, SplitSources):
        return torch.cat([sources.blocks, sources.partial.unsqueeze(-2)], dim=-2).float()
    return sources


def torch_source_products(sources, rstd=None):
    """``source_products`` as torch ops on the stack: its square, or its product with ``rstd``."""
    stacked = stacked_sources(sources)
    return stacked.square() if rstd is None else stacked * rstd


def torch_norm_gradient_products(stacked, normed_grad, logits_term=None):
    """``norm_gradient_products`` as torch ops, overwriting what it overwrites: the output's term with the sum and the
    logits' term with the products."""
    stacked = stacked_sources(stacked)
    if isinstance(normed_grad, OuterProductFactors):
        return outer_normed_gradient(normed_grad, stacked.shape) * stacked
    normed_grad = normed_grad.view(stacked.shape).add_(logits_term.view(stacked.shape))
    return torch.mul(normed_grad, stacked, out=logits_term.view(stacked.shape))


def torch_source_gradients(
    stacked, normed_grad, rstd, square_grads, *, block_dtype, partial_dtype, need_blocks, need_partial
):
    """``source_gradients`` as torch ops in autograd's order: the product's gradient plus the square's, the cast of
    the cat's ``.float()`` undone, and cat's backward narrowing, a source of another dtype taking a cast copy."""
    stacked = stacked_sources(stacked)
    if isinstance(normed_grad, OuterProductFactors):
        normed_grad = outer_normed_gradient(normed_grad, stacked.shape)
    grad = normed_grad.view(stacked.shape) * rstd + square_grads * (stacked * 2.0)
    grad = grad.to(torch.promote_types(block_dtype, partial_dtype))
    n_sources = stacked.shape[-2]
    dblocks = grad.narrow(-2, 0, n_sources - 1).to(block_dtype) if need_blocks else None
    dpartial = grad.narrow(-2, n_sources - 1, 1).squeeze(-2).to(partial_dtype) if need_partial else None
    return dblocks, dpartial


def torch_ordered_matmul(a: torch.Tensor, b: torch.Tensor, *, on_copy=None) -> torch.Tensor:
    """``ordered_matmul``'s values as torch's elementwise ops: the products ``a[..., :, k] * b[..., k, :]`` added one at
    a time from ``k = 0``, the first taken as it is, each a separate CUDA kernel rounding once, so none fuses into an
    FMA. It copies no operand, so ``on_copy`` is never called; its output takes the layout torch's ops give it."""
    total = a[..., :, 0, None] * b[..., None, 0, :]
    for k in range(1, a.shape[-1]):
        total = total + a[..., :, k, None] * b[..., None, k, :]
    return total


# Each launch function of ``halo.kernels.block_attention_residual`` the family module calls, and its torch form.
TORCH_LAUNCH_FORMS = {
    "norm_gradient_products": torch_norm_gradient_products,
    "ordered_matmul": torch_ordered_matmul,
    "source_gradients": torch_source_gradients,
    "source_products": torch_source_products,
}


def expected_backwards(text_config) -> int:
    """Kernel backwards of one step: every decoder layer run (a looped layer once per pass) has an MLP input and, past
    layer 0, an attention input, then the final residual and one message read per looped layer and later pass. Each
    runs its backward once, a checkpointed layer's after its recompute."""
    looped = text_config.loop_layer_index_end - text_config.loop_layer_index_start
    later_passes = text_config.loop_num_passes - 1
    decoder = 2 * (text_config.num_hidden_layers + looped * later_passes) - 1
    return decoder + 1 + looped * later_passes
