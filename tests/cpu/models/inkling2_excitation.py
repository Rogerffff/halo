"""Values that put the tiny Inkling 2 models where a wrongly fused kernel path gives a wrong answer: the parameters
upstream starts at a degenerate value, and the clipping overrides under which a wrong clip shows."""

import torch

# Clip thresholds near the tiny models' head-vector norms, so some vectors clip and some do not, and a log-scaling
# floor below a short row's positions, so the log scale is not one: the overrides under which a wrong clip shows.
TINY_INKLING2_CLIPPING = {"qk_l2_clip_threshold": 1.2, "rel_l2_clip_threshold": 0.4, "log_scaling_n_floor": 4}


def excite_fused_paths(model, *, seed: int = 0) -> None:
    """Values for the parameters upstream starts where a wrongly fused path still gives the right answer: every
    attention residual and message query (zero makes each softmax uniform), Mini's message-gate projections, the short
    convolutions' static taps (zero) and the q/k and relative-bias norm scales (one). Seeded, so two calls match."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".query"):
                values = torch.randn(param.shape, generator=generator)
            elif "_message_gate." in name and "_proj." in name:
                values = torch.randn(param.shape, generator=generator) * 0.2
            elif name.endswith(".static_weight"):
                values = torch.randn(param.shape, generator=generator) * 0.1
            elif name.endswith(".norm.scale"):
                values = 1 + 0.3 * torch.randn(param.shape, generator=generator)
            else:
                continue
            param.copy_(values)
