# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @Rogerffff
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Inkling-2-Mini's one-GPU LoRA reference row trains under reentrant gradient checkpointing, so each of its 48
decoder-layer calls runs twice per step. On small steps much of the time goes to the host launching operations; on
large steps it goes to chains of small eager fp32 operations. Five changes, all on Hopper, the first four for Mini
only. The figures are from H200s, each change measured against its own switch or the commit before it.

1. One Triton kernel per chain of small operations. Before, the softcapped SwiGLU, the norms, the gates, the
   logit softcap, the residual sums and the static short convolutions each ran as separate eager operations. Now
   each chain is one to a few launches that round as upstream does, in the base's bits. Large steps spend less GPU
   time and memory.
2. Both checkpointed passes replayed as CUDA graphs. Before, the host launched every operation of the 48 layer
   calls twice per step. Now each layer's first pass and its recompute replay as graphs, on fixed-shape sequences
   of one unpacked document, so on small steps the GPU waits less for the host.
3. A relative-attention kernel. Before, PyTorch's FlexAttention ran one sequence per call and read a relative logit
   for every score. Now a kernel derived from its templates takes the batch in one call, runs 128-key blocks, and
   on a global layer steps the far key blocks without reading a logit. The 128-key blocks alone add 3.3% to 10.3%
   tokens per second.
4. Less copying around the attention residuals. Before, the sources were stacked into a copy, each message gate
   computed the same row factor, and the small matmuls ran on cuBLAS. Now the sources are read in place, the gates
   share one row factor, the sinks scale in one launch each way, and matmuls with an inner dimension of 2 to 5 sum
   in one fixed order.
5. AdamWBF16 steps many tensors per launch. Before, on Hopper each launch took one parameter tensor; now one launch
   takes up to 256, for every model that uses it. This one was not measured on its own.

Values leave the base's bits in four places. Three are defaults with a `HALO_` switch each: the small matmuls, the
128-key blocks and the far-block loop. The fourth is the attention kernel's relative-logit gradient where an fp32
score gradient is subnormal. At the 38 shapes we ran, 25 steps stay inside the three loss bounds the reference kit
checks, and no peak rose above the base's. On any other GPU, Mini runs the base path, and Inkling-2-Small keeps it
everywhere.

## Result

Tokens per second per GPU on one H200, the geometric mean over the reference row's points: 2,427.7 on `base_commit`
and 5,328.6 with the change, a gain of 2.1949 (+119.49%). `compare.py run` measured both sides in one job: 25 steps a
launch, seed 42, one discarded warm-up launch a side, three interleaved repeats a side. All nine points that fit are
outside noise, and every repeat passed the kit's checks.

| Point | Base | With the change |
|---|---|---|
| seq 1k, batch 1 | 1,134.2 | 3,269.1 |
| seq 1k, largest batch that fits (16) | 2,693.5 | 6,643.4 |
| seq 2k, batch 1 | 2,195.9 | 4,251.1 |
| seq 2k, largest batch that fits (8) | 2,857.4 | 6,361.7 |
| seq 4k, batch 1 | 2,664.7 | 5,201.5 |
| seq 4k, largest batch that fits (5) | 2,889.9 | 6,199.4 |
| seq 8k, batch 1 | 2,723.3 | 5,597.5 |
| seq 8k, largest batch that fits (2) | 2,801.6 | 5,910.0 |
| seq 16k, batch 1, also the largest batch that fits | 2,601.0 | 5,527.8 |

Seq 32k does not fit on the base or with the change at batch 1, so neither of its two points is measured.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

One GPU. We measured on H200 only, and the result holds for H200 alone. One run of the command takes about 6
minutes from an empty scratch root and model cache; the manifest's notes say how that splits.
The whole row runs with `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base
d18283633f241412d888c2d9a3c3858698be38bd` inside the `hopper-1.3.0` image, the release `base_commit` is on, and
`compare.py report` prints the result.

## What it builds on

- PyTorch 2.11.0's FlexAttention Triton templates (`torch/_inductor/kernel/flex/templates/`) and the delta and
  captured-gradient steps of its backward lowering, under PyTorch's BSD-3-Clause license.
  `halo/kernels/inkling2_relative_attention.py` is derived from them and carries that license in its header.
  https://github.com/pytorch/pytorch/tree/v2.11.0/torch/_inductor/kernel/flex
- Hugging Face transformers 5.24.1, `modeling_inkling2_loop.py`, under the Apache-2.0 license. Six forwards are
  copied from it: `halo/models/families/inkling2_residual_add.py` copies those of Mini's four decoder-layer classes,
  and `halo/models/families/inkling2_logit_softcap.py` those of `Inkling2LoopForCausalLM` and
  `Inkling2LoopForConditionalGeneration`. Each copy routes the residual sums or the head's softcap to Halo's kernels,
  and each file's header names the copied functions, says what changed and carries the license.

## Limits

- Every kernel and both CUDA-graph tiers run only on Hopper and serve only Inkling-2-Mini; AdamWBF16's multi-tensor
  launch is the one part that serves other models. Elsewhere Mini takes the base path.
- Values leave the base's bits in four places, three of them with a switch. The nearest any step came to a loss
  bound at the nine points is step 4 at 1024x1, 2.2012% against 5%.
- The CUDA graphs replay only fixed-shape rows of one unpacked document. Halo's own Mini recipe sets `packing: true`,
  so they do not apply to it, and no packed run was timed.
- The recompute graphs save no time on large steps: on an earlier tree the step ran 0.69% longer with them at 4096x5
  and 0.85% longer at 1024x16.
- The output-gate, SwiGLU and message-gate kernels' block shapes were not tuned.
- The image's whole CPU suite has not finished on any tree of the branch. Of 130 failing or erroring tests named in
  about half of it, 125 fail or error on `base_commit` too, 3 pass on both and 2 did not run; the 47 failures in one
  of eight shards give the same result on `base_commit`, and the other seven shards did not finish.
- The manifest's `limitations` field has the rest: the far-block loop's cost on short rows, start-up on a cold
  cache, fallbacks that log no warning, two test mutations that survive, and what was not covered.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Rogerffff, 2026-12-02
