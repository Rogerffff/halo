"""References for the head-vector norm kernels of ``halo/kernels/head_vector_norm.py``: upstream's four norm modules
called through their captured forwards (the baseline); an op-by-op mirror of the kernels, every elementwise step one
torch op rounding once and the backward in the order of autograd's nodes, which also stands in for the kernels on CPU;
the input forms and gradient layouts callers hand them; and a recorder of the reductions torch runs."""

import torch
from torch.autograd.function import once_differentiable
from torch.utils._python_dispatch import TorchDispatchMode
from transformers.models.inkling2_loop import modeling_inkling2_loop as loop_modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.models.families.inkling2 import UPSTREAM_HEAD_NORM_FORWARDS

# The clip's ``norm + 1e-6``, upstream's literal.
CLIP_EPS = 1e-6
NORM_KINDS = ("l2_clip", "scaled_l2_clip", "log_scaled_l2_clip", "rms_norm")


def build_upstream_head_norm(kind, heads, width, *, threshold=1.0, scale=None, config=None, eps=1e-6, device="cpu"):
    """Upstream's ``kind`` module (Inkling-2-Mini's class) for ``[B, N, heads, width]`` vectors, ``scale`` frozen in
    it, as a function of ``(x, position_ids)`` that calls its captured forward; ``config`` gives a log-scaled clip its
    ``log_scaling_alpha`` and ``log_scaling_n_floor``."""
    if kind == "rms_norm":
        module = loop_modeling.Inkling2LoopUnweightedRMSNorm(eps)
        return lambda x, position_ids=None: UPSTREAM_HEAD_NORM_FORWARDS["Inkling2LoopUnweightedRMSNorm"](module, x)
    if kind == "l2_clip":
        module = loop_modeling.Inkling2LoopL2Clip(threshold)
        return lambda x, position_ids=None: UPSTREAM_HEAD_NORM_FORWARDS["Inkling2LoopL2Clip"](module, x)
    if kind == "scaled_l2_clip":
        module = loop_modeling.Inkling2LoopScaledL2Clip(heads, width, threshold)
        forward = UPSTREAM_HEAD_NORM_FORWARDS["Inkling2LoopScaledL2Clip"]
    else:
        module = loop_modeling.Inkling2LoopLogScaledL2Clip(config or Inkling2LoopTextConfig(), heads, width, threshold)
        # The module's own L2 clip gets an fp32 input, which the patched forward leaves to upstream.
        forward = UPSTREAM_HEAD_NORM_FORWARDS["Inkling2LoopLogScaledL2Clip"]
    module.to(device)
    with torch.no_grad():
        module.scale.copy_(scale)
    module.scale.requires_grad_(False)
    return lambda x, position_ids=None: forward(module, x, position_ids)


def upstream_head_norm(kind, x, *, threshold=1.0, scale=None, position_ids=None, config=None, eps=1e-6):
    """``build_upstream_head_norm``'s module over ``x`` ``[B, N, H, D]``."""
    build = build_upstream_head_norm(
        kind, *x.shape[-2:], threshold=threshold, scale=scale, config=config, eps=eps, device=x.device
    )
    return build(x, position_ids)


def _clip_terms(n, threshold):
    """``r = 1 / (n + 1e-6)``, ``p = r * threshold`` (``Tensor.__rtruediv__``) and ``f = clamp(p, max=1)``, which
    keeps a NaN."""
    r = torch.reciprocal(n + CLIP_EPS)
    p = r * threshold
    return r, p, torch.where(p > 1, 1.0, p)


def _scaled(x, scale):
    return x.float() if scale is None else x.float() * scale.float()


def _sum_to_vector(product):
    """Autograd's ``sum_to`` of a per-vector factor's gradient: a width of one is left unsummed, as a sum would turn its
    -0.0 into +0.0."""
    return product.sum(-1, keepdim=True) if product.shape[-1] > 1 else product


def _broadcast_tau(tau):
    """The kernels' ``[B or 1, N]`` log scale as upstream multiplies it, ``[B or 1, N, 1, 1]``."""
    return tau[..., None, None]


def mirror_clip(x, threshold, scale=None, tau=None):
    """The clip's output and the per-vector norm ``[..., 1]`` the kernel saves; ``tau`` ``[B or 1, N]``."""
    u = _scaled(x, scale)
    n = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    z = u * _clip_terms(n, threshold)[2]
    if tau is not None:
        z = z.to(x.dtype).float() * _broadcast_tau(tau)
    return z.to(x.dtype), n


def mirror_clip_backward(x, grad, n, threshold, scale=None, tau=None, *, norm_form="grad_times_ratio"):
    """``dx`` through ``ToCopyBackward`` (and for ``tau`` the log scale's ``MulBackward0`` and two roundings),
    ``MulBackward0`` of ``u * f`` (``f``'s gradient a ``sum_to``), ``ClampBackward1``, ``MulBackward1`` by the
    threshold, ``ReciprocalBackward0`` and ``LinalgVectorNormBackward0``, the two gradients of ``u`` summed, then the
    scale's ``MulBackward0``. ``norm_form`` picks the norm backward's grouping: ``grad * (u / n)`` (torch's) or
    ``u * (grad / n)``, zeroed where ``n == 0``."""
    u = _scaled(x, scale)
    gz = grad.float()
    if tau is not None:
        gz = (gz * _broadcast_tau(tau)).to(x.dtype).float()
    r, p, f = _clip_terms(n, threshold)
    grad_f = _sum_to_vector(gz * u)
    grad_r = torch.where(p <= 1, grad_f, 0.0) * threshold
    grad_n = -grad_r * (r * r)
    if norm_form == "grad_times_ratio":
        through_norm = grad_n * torch.where(n == 0, 0.0, u / n)
    else:
        through_norm = u * torch.where(n == 0, 0.0, grad_n / n)
    grad_u = gz * f + through_norm
    if scale is not None:
        grad_u = grad_u * scale.float()
    return grad_u.to(x.dtype)


def mirror_rms(x, eps):
    """The RMS norm's output and the per-vector ``rsqrt(mean(u * u) + eps)`` ``[..., 1]`` the kernel saves."""
    u = x.float()
    r = torch.rsqrt((u * u).mean(-1, keepdim=True) + eps)
    return (u * r).to(x.dtype), r


def mirror_rms_backward(x, grad, r):
    """``dx`` through ``ToCopyBackward``, ``MulBackward0`` of ``u * r`` (``r``'s gradient a ``sum_to``),
    ``RsqrtBackward0`` as ``(-0.5 * g) * ((r * r) * r)``, ``MeanBackward1`` (a power-of-two width divides exactly, as
    CUDA's multiply by the reciprocal does) and ``PowBackward0`` as ``g * (2.0 * u)``, the two gradients of ``u``
    summed."""
    u = x.float()
    gf = grad.float()
    grad_r = _sum_to_vector(gf * u)
    grad_mean = (grad_r * -0.5) * ((r * r) * r)
    grad_square = grad_mean / u.shape[-1]
    return (gf * r + grad_square * (u * 2.0)).to(x.dtype)


class MirrorHeadVectorNorm(torch.autograd.Function):
    """The mirror with the kernels' autograd shape: the input and the per-vector statistic saved, the backward
    written out."""

    @staticmethod
    def forward(ctx, x, scale, tau, threshold, eps, rms):
        out, stat = mirror_rms(x, eps) if rms else mirror_clip(x, threshold, scale, tau)
        ctx.save_for_backward(x, scale, tau, stat)
        ctx.constants = (threshold, rms)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, scale, tau, stat = ctx.saved_tensors
        threshold, rms = ctx.constants
        dx = mirror_rms_backward(x, grad, stat) if rms else mirror_clip_backward(x, grad, stat, threshold, scale, tau)
        return dx, None, None, None, None, None


def mirror_head_vector_l2_clip(x, threshold, scale=None, tau=None):
    """``head_vector_l2_clip`` on the mirror, on any device."""
    return MirrorHeadVectorNorm.apply(x, scale, tau, float(threshold), 0.0, False)


def mirror_head_vector_rms_norm(x, eps):
    """``head_vector_rms_norm`` on the mirror, on any device."""
    return MirrorHeadVectorNorm.apply(x, None, None, 0.0, float(eps), True)


def head_vectors(batch, length, heads, width, *, seed, device="cpu", dtype=torch.bfloat16, scale=1.0):
    """``[batch, length, heads, width]`` Gaussian head vectors whose norms spread over a factor of about 30 around
    ``scale * sqrt(width)``, with an all-zero vector, one of subnormals and one of huge entries."""
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(batch, length, heads, width, generator=generator, device=device)
    spread = torch.exp(torch.randn(batch, length, heads, 1, generator=generator, device=device) * 1.2)
    x = x * spread * scale
    flat = x.view(-1, width)
    if flat.shape[0] > 2:
        flat[0] = 0.0
        flat[1] = torch.randn(width, generator=generator, device=device) * 1e-39
        flat[2] = torch.randn(width, generator=generator, device=device) * 1e30
    return x.to(dtype)


def cotangent(shape, *, seed, device="cpu", dtype=torch.bfloat16):
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=generator, device=device).mul(1e-2).to(dtype)


def head_major(t):
    """``t`` ``[B, N, H, D]`` with ``[B, H, N, D]`` storage, the layout ``inkling2_relative_flex`` hands back the
    gradients of the transposed queries, keys and values in."""
    return t.transpose(1, 2).contiguous().transpose(1, 2)


def channel_major(t):
    """``t`` ``[B, N, H, D]`` with ``[B, H, D, N]`` storage: a sliding layer's keys and values on a packed row, whose
    short convolution's ``index_add`` leaves ``[B, H * D, N]`` contiguous before it is transposed back."""
    return t.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)


def padded_head_major_slice(t):
    """``t`` ``[B, N, H, D]`` as the first ``N`` positions of a head-major buffer of ``max(N + 1, 129)``: the layout
    ``inkling2_relative_flex``'s padding of a short row would hand back were ``F.pad``'s backward a slice, not a
    copy."""
    batch, length, heads, width = t.shape
    padded = t.new_zeros(batch, heads, max(length + 1, 129), width)
    padded[:, :, :length] = t.transpose(1, 2)
    return padded[:, :, :length].transpose(1, 2)


def off_alignment(t):
    """``t``'s values contiguous at one element past a 16-byte boundary."""
    return torch.cat([t.new_zeros(1), t.reshape(-1)])[1:].view(t.shape)


# A ``[B, N, H, D]`` gradient's values in layouts a caller may hand back: dense in any order, views that are not dense,
# and a dense one off 16-byte alignment.
GRADIENT_LAYOUTS = {
    "token-major": lambda t: t,
    "head-major": head_major,
    "batch-major copy": lambda t: t.permute(1, 0, 2, 3).contiguous().permute(1, 0, 2, 3),
    "width outermost": lambda t: t.permute(3, 0, 1, 2).contiguous().permute(1, 2, 3, 0),
    "expanded": lambda t: t[:, :1].expand(t.shape),
    "every other position": lambda t: torch.cat([t, t], dim=1)[:, ::2],
    "sliced width": lambda t: torch.cat([t, t], dim=-1)[..., : t.shape[-1]],
    "padded head-major slice": padded_head_major_slice,
    "off alignment": off_alignment,
}


def _merged_heads_view(merged_layout):
    def form(leaf):
        batch, length, heads, width = leaf.shape
        source = merged_layout(leaf.reshape(batch, length, heads * width))
        return source, source.view(batch, length, heads, width)

    return form


# The input forms a norm may take from a ``[B, N, H, D]`` leaf, each ``leaf -> (observed, input)``: ``input`` the
# tensor the norm takes and ``observed`` the one whose gradient a comparison reads. The model's projections hand their
# norms a ``view`` of a token-major ``[B, N, H * D]`` source; autograd reshapes ``dx`` back to that source, the
# observed tensor. The kernels take these two forms.
KERNEL_INPUT_FORMS = {
    "token-major view": _merged_heads_view(lambda t: t),
    "token-major": lambda leaf: (leaf, leaf),
}
# The forms that run upstream's forward: a packed row's sliding keys and values (a channel-major source), and inputs
# that are not contiguous or not at a 16-byte-aligned address.
UPSTREAM_INPUT_FORMS = {
    "channel-major view": _merged_heads_view(lambda t: t.transpose(1, 2).contiguous().transpose(1, 2)),
    "channel-major": lambda leaf: (channel_major(leaf),) * 2,
    "head-major": lambda leaf: (head_major(leaf),) * 2,
    "every other position": lambda leaf: (torch.cat([leaf, leaf], dim=1)[:, ::2],) * 2,
    "off alignment": lambda leaf: (off_alignment(leaf),) * 2,
}


def layout_of(t):
    """``t``'s sizes and strides over its dimensions of more than one entry: what places its entries in memory (a
    dimension of one entry may carry any stride)."""
    return tuple((size, stride) for size, stride in zip(t.shape, t.stride(), strict=True) if size > 1)


class ReductionRecorder(TorchDispatchMode):
    """Records the input of each vector norm, mean and sum torch runs on a device inside the mode, forward and
    backward: ``(op, layout, 16-byte aligned, values)``."""

    OPS = (torch.ops.aten.linalg_vector_norm.default, torch.ops.aten.mean.dim, torch.ops.aten.sum.dim_IntList)

    def __init__(self):
        super().__init__()
        self.records = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in self.OPS and args[0].device.type != "meta":
            t = args[0]
            self.records.append((func.overloadpacket.__name__, layout_of(t), t.data_ptr() % 16 == 0, t.clone()))
        return func(*args, **(kwargs or {}))
