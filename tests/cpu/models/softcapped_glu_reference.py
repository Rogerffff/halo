"""References for Inkling 2's softcapped SwiGLU kernel: the fp64 closed form with an explicit backward (the oracle), an
fp32 op-by-op mirror of upstream's eager graph whose knobs name each way torch's CUDA rounding departs from its CPU
rounding, the input sets the kernel tests sweep, and the bit-level comparisons they report."""

import dataclasses

import torch
from torch.autograd.function import once_differentiable

_INT_VIEW = {
    torch.float64: torch.int64,
    torch.float32: torch.int32,
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
}
# Both saturations, both signs, zeros, subnormals, overflow and the points where sigmoid's exp(-x) overflows.
_SPECIAL_VALUES = (
    0.0, -0.0, 1.0, -1.0, 4.0, -4.0, 25.0, -25.0, 1e-3, -1e-3, 17.0, -17.0, 40.0, -40.0, 87.5, -87.5, 88.5, -88.5,
    104.0, -104.0, 1e4, -1e4, 1e30, -1e30, 3e38, -3e38, 1.2e-38, -1.2e-38, 1e-39, -1e-39, 9.2e-41, -9.2e-41,
    float("inf"), float("-inf"), float("nan"),
)  # fmt: skip


@dataclasses.dataclass(frozen=True)
class MirrorOrder:
    """How the mirror rounds. ``division``: ``"true"`` (torch on CPU) or ``"reciprocal"`` (torch on CUDA multiplies by
    the fp32 reciprocal of a Python scalar divisor). ``sigmoid``: ``"torch"`` (this build's ``torch.sigmoid``) or
    ``"exp"`` (``1 / (1 + exp(-x))``, the CUDA kernel's form). ``tanh_fma``: ``tanh_backward`` as ``grad * fma(-t, t,
    1)`` (an nvcc contraction) instead of ``grad * (1 - t * t)``."""

    division: str
    sigmoid: str
    tanh_fma: bool


CPU_ORDER = MirrorOrder(division="true", sigmoid="torch", tanh_fma=False)
CUDA_ORDER = MirrorOrder(division="reciprocal", sigmoid="exp", tanh_fma=True)


def _compute_dtype(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def closed_forward(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """The closed form at fp64 for fp64 operands, else at fp32 (upstream's precision), rounded once to their dtype."""
    dtype = _compute_dtype(gate)
    g, u = gate.to(dtype), up.to(dtype)
    out = gate_cap * torch.tanh(g / gate_cap) * torch.sigmoid(g) * (up_cap * torch.tanh(u / up_cap))
    return out.to(gate.dtype)


def closed_backward(
    gate: torch.Tensor, up: torch.Tensor, grad_out: torch.Tensor, gate_cap: float, up_cap: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``d_gate = go * su * ((1 - t^2) * s + sg * s * (1 - s))`` and ``d_up = go * sg * s * (1 - tu^2)``."""
    dtype = _compute_dtype(gate)
    g, u, go = gate.to(dtype), up.to(dtype), grad_out.to(dtype)
    t, tu, s = torch.tanh(g / gate_cap), torch.tanh(u / up_cap), torch.sigmoid(g)
    sg, su = gate_cap * t, up_cap * tu
    d_gate = go * su * ((1 - t * t) * s + sg * s * (1 - s))
    d_up = go * sg * s * (1 - tu * tu)
    return d_gate.to(gate.dtype), d_up.to(up.dtype)


class ClosedSoftcappedSwiGLU(torch.autograd.Function):
    """The closed form over ``gate, up`` of any matching shape, views allowed, saving only them, as the kernel does."""

    @staticmethod
    def forward(ctx, gate, up, gate_cap, up_cap):
        ctx.save_for_backward(gate, up)
        ctx.caps = (gate_cap, up_cap)
        return closed_forward(gate, up, gate_cap, up_cap)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        gate, up = ctx.saved_tensors
        return (*closed_backward(gate, up, grad_out, *ctx.caps), None, None)


def oracle(gate, up, grad_out, gate_cap, up_cap) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Output and both gradients at fp64."""
    g, u, go = gate.double(), up.double(), grad_out.double()
    return (closed_forward(g, u, gate_cap, up_cap), *closed_backward(g, u, go, gate_cap, up_cap))


def _fma32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    # The fp32 product is exact in fp64; one fp64 rounding of the sum, then fp32 (double rounding, wrong only on rare
    # ties).
    return (a.double() * b.double() + c.double()).float()


def _divide(x: torch.Tensor, cap: float, order: MirrorOrder) -> torch.Tensor:
    if order.division == "true":
        return x / cap
    return x * (torch.tensor(1.0, dtype=torch.float32) / torch.tensor(cap, dtype=torch.float32))


def _sigmoid(x: torch.Tensor, order: MirrorOrder) -> torch.Tensor:
    return torch.sigmoid(x) if order.sigmoid == "torch" else 1.0 / (1.0 + torch.exp(-x))


def _tanh_backward(grad: torch.Tensor, t: torch.Tensor, order: MirrorOrder) -> torch.Tensor:
    if order.tanh_fma:
        return grad * _fma32(-t, t, torch.ones_like(t))
    return grad * (1 - t * t)


def mirror_terms(gate, up, gate_cap, up_cap, order: MirrorOrder) -> dict[str, torch.Tensor]:
    """Every fp32 intermediate of upstream's forward, rounded as ``order`` says."""
    g, u = gate.float(), up.float()
    t = torch.tanh(_divide(g, gate_cap, order))
    sg = t * gate_cap
    s = _sigmoid(g, order)
    tu = torch.tanh(_divide(u, up_cap, order))
    return {"t": t, "sg": sg, "s": s, "p": sg * s, "tu": tu, "su": tu * up_cap}


def mirror_forward(gate, up, gate_cap, up_cap, order: MirrorOrder) -> torch.Tensor:
    terms = mirror_terms(gate, up, gate_cap, up_cap, order)
    return (terms["p"] * terms["su"]).to(gate.dtype)


def mirror_backward(gate, up, grad_out, gate_cap, up_cap, order: MirrorOrder) -> tuple[torch.Tensor, torch.Tensor]:
    """Both gradients in the node order of upstream's backward: ``MulBackward0`` of ``p * su`` and of ``sg * s``, then
    each softcap's ``MulBackward`` by its bound, ``TanhBackward0`` and ``DivBackward``, ``SigmoidBackward0`` as ``(g *
    (1 - s)) * s``, and the sum where the fp32 gate's two uses meet."""
    terms = mirror_terms(gate, up, gate_cap, up_cap, order)
    go = grad_out.float()
    grad_p, grad_su = go * terms["su"], go * terms["p"]
    grad_sg, grad_s = grad_p * terms["s"], grad_p * terms["sg"]
    grad_u = _divide(_tanh_backward(grad_su * up_cap, terms["tu"], order), up_cap, order)
    grad_g_tanh = _divide(_tanh_backward(grad_sg * gate_cap, terms["t"], order), gate_cap, order)
    grad_g_sigmoid = (grad_s * (1 - terms["s"])) * terms["s"]
    return (grad_g_tanh + grad_g_sigmoid).to(gate.dtype), grad_u.to(up.dtype)


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise: the same bit pattern (so -0 != +0), or both NaN."""
    same = a.contiguous().view(_INT_VIEW[a.dtype]) == b.contiguous().view(_INT_VIEW[b.dtype])
    return same | (torch.isnan(a) & torch.isnan(b))


def _bits(x: torch.Tensor) -> str:
    width = {torch.int16: 4, torch.int32: 8, torch.int64: 16}[_INT_VIEW[x.dtype]]
    return f"0x{int(x.reshape(1).view(_INT_VIEW[x.dtype]).item()) & ((1 << (4 * width)) - 1):0{width}x}"


def mismatch_report(got: torch.Tensor, want: torch.Tensor, inputs: dict[str, torch.Tensor], limit: int = 5) -> dict:
    """How many entries of ``got`` differ in bits from ``want`` (NaN matching NaN), the share that agree, and the first
    ``limit`` that differ with their flat index, ``inputs``' values there and both results, as value and bits."""
    equal = bits_equal(got, want).reshape(-1)
    differ = (~equal).nonzero().flatten()[:limit].tolist()
    first = []
    for index in differ:
        at = {name: tensor.reshape(-1)[index] for name, tensor in inputs.items()}
        entry = {name: f"{value.item()!r} ({_bits(value)})" for name, value in at.items()}
        for name, tensor in (("got", got), ("want", want)):
            value = tensor.reshape(-1)[index]
            entry[name] = f"{value.item()!r} ({_bits(value)})"
        first.append({"index": index, **entry})
    total = equal.numel()
    mismatched = total - int(equal.sum().item())
    return {"mismatched": mismatched, "total": total, "share_equal": 1.0 - mismatched / max(total, 1), "first": first}


def vjp(forward, gate, up, grad_out, *, packed: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Output and both gradients of ``forward(gate, up)`` for ``grad_out``. ``packed`` hands ``forward`` the halves of
    one ``[..., 2I]`` block, as the EP layer's ``chunk`` does, and splits the block's gradient back into them."""
    if packed:
        block = torch.cat([gate.detach(), up.detach()], dim=-1).requires_grad_()
        out = forward(*block.chunk(2, dim=-1))
        out.backward(grad_out)
        return (out.detach(), *block.grad.chunk(2, dim=-1))
    gate, up = gate.detach().clone().requires_grad_(), up.detach().clone().requires_grad_()
    out = forward(gate, up)
    out.backward(grad_out)
    return out.detach(), gate.grad, up.grad


def saved_tensor_bytes(fn, *inputs: torch.Tensor) -> tuple[int, int]:
    """Bytes of the distinct storages autograd saves for the backward of ``fn(*inputs)``: those it allocated, and those
    of ``inputs`` it keeps alive."""
    storages: dict[int, int] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        storages[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn(*inputs)
    held = {t.untyped_storage().data_ptr() for t in inputs}
    return (
        sum(n for ptr, n in storages.items() if ptr not in held),
        sum(n for ptr, n in storages.items() if ptr in held),
    )


def realistic_inputs(
    rows: int, width: int, dtype: torch.dtype, seed: int, *, device="cpu", gate_scale=3.0, up_scale=3.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gaussian gate, up and output cotangent, with a 2% heavy tail that reaches both saturations (|gate| to ~60,
    |up| to ~400 at the default scales)."""
    generator = torch.Generator(device=device).manual_seed(seed)

    def normal() -> torch.Tensor:
        return torch.randn(rows, width, generator=generator, device=device, dtype=torch.float64)

    gate, up = normal() * gate_scale, normal() * up_scale
    tail = torch.rand(rows, width, generator=generator, device=device, dtype=torch.float64) < 0.02
    gate, up = torch.where(tail, gate * 20, gate), torch.where(tail, up * 130, up)
    return gate.to(dtype), up.to(dtype), (normal() * 1e-2).to(dtype)


def bf16_patterns(device="cpu") -> torch.Tensor:
    """All 65,536 bf16 bit patterns, NaNs and infinities included."""
    return torch.arange(-32768, 32768, dtype=torch.int32, device=device).to(torch.int16).view(torch.bfloat16)


def special_values(device="cpu") -> torch.Tensor:
    return torch.tensor(_SPECIAL_VALUES, dtype=torch.float32, device=device).to(torch.bfloat16)


def exhaustive_sets(device="cpu", partners: int = 64, seed: int = 9) -> dict[str, tuple[torch.Tensor, ...]]:
    """Every bf16 gate against ``partners`` up values, and every bf16 up against as many gate values: the special
    values, then a log-spread Gaussian. The cotangents are Gaussian at 1e-2 with columns of 1 and -0."""
    generator = torch.Generator(device=device).manual_seed(seed)
    specials = special_values(device)
    spread = torch.logspace(-3, 2.5, partners - specials.numel(), device=device)
    body = torch.randn(partners - specials.numel(), generator=generator, device=device) * spread
    others = torch.cat([specials, body.to(torch.bfloat16)])
    patterns = bf16_patterns(device)
    grad = (torch.randn(patterns.numel(), partners, generator=generator, device=device) * 1e-2).to(torch.bfloat16)
    grad[:, :2] = torch.tensor([1.0, -0.0], device=device).to(torch.bfloat16)
    swept = patterns[:, None].expand(-1, partners).contiguous()
    fixed = others[None, :].expand(patterns.numel(), -1).contiguous()
    return {"every bf16 gate": (swept, fixed, grad), "every bf16 up": (fixed, swept, grad)}
