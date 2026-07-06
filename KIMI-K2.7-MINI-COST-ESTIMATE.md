# Aviskaar Models — Technical Cost Estimation

> Companion to `KIMI-K2.7-MINI-SPEC.md` / `KIMI-K2.7-MINI-PLAN.md`. Covers hardware requirements,
> why a single 16GB consumer GPU is insufficient for full-parameter training, and time/cost
> estimates for renting cloud GPUs (RunPod pricing, checked July 2026).
>
> All figures below are estimates, not benchmarks — see §5 for the assumptions driving them and
> how to tighten them once a real training run produces measured throughput.

---

## 1. Model Sizes (recap)

| Variant | Total params | Active params/fwd pass | Hidden | Layers | Routed experts | Top-k |
|---|---|---|---|---|---|---|
| **Aviskaar-XXS** | 0.29B (measured) | ~0.11B | 896 | 14 | 24 | 2 |
| **Aviskaar-XS** | 1.34B (measured) | ~0.32B | 1,536 | 18 | 40 | 4 |
| **Aviskaar-S** | 3.74B (measured) | ~0.93B | 2,048 | 20 | 60 | 6 |
| **Aviskaar-M** | 4.80B (measured) | ~1.09B | 2,048 | 24 | 64 | 6 |
| **Aviskaar-L** | 6.41B (measured) | ~1.53B | 2,304 | 26 | 56 | 6 |

Measured by actually instantiating `KimiK27MiniModel` (see `pkg/llms_from_scratch/kimi_k27_mini.py`),
not just the back-of-envelope estimates in the original SPEC — real QLoRA/MLA attention has fewer
params than the `4·d²` approximation used there.

---

## 2. Why 16GB VRAM is not enough

The core issue: **AdamW optimizer state size scales with *total* parameters** (every one of the 60
routed experts needs a persistent momentum + variance buffer), **not active parameters** — even
though only 6-of-60 experts run per token, all 60 must be stored and optimized. This is the
standard MoE memory trap: sparse compute, dense memory footprint.

### Per-parameter byte cost by training configuration

| Component | bytes/param | Notes |
|---|---|---|
| Weights (bf16) | 2 | |
| Gradients (bf16) | 2 | |
| AdamW optimizer state (fp32, 2 moments) | 8 | Standard, most stable |
| AdamW optimizer state (8-bit, bitsandbytes) | 2 | ~4x smaller, small quality risk |

### Full-parameter training memory (weights + grads + optimizer, before activations)

| Variant | Total params | fp32-Adam total | 8-bit-Adam total |
|---|---|---|---|
| Aviskaar-S | 3.74B | **~44.9 GB** | **~22.4 GB** |
| Aviskaar-M | 4.80B | ~57.6 GB | ~28.8 GB |
| Aviskaar-L | 6.41B | ~76.9 GB | ~38.5 GB |

**None fit in 16GB**, even with 8-bit optimizer states and before counting activation memory
(which scales with batch size × context length × hidden size × layers).

### Paths to fit on a 16GB card

1. **CPU-offload the optimizer** (bitsandbytes paged AdamW, or DeepSpeed ZeRO-2/3 offload) — GPU
   only holds bf16 weights + bf16 grads (~15GB for Aviskaar-S), optimizer state lives in system RAM
   (need ~30GB+ RAM). Keeps Aviskaar-S as designed; slower due to PCIe traffic.
2. **Use Aviskaar-XS or Aviskaar-XXS instead** (see §2.1 below) — built specifically to avoid this
   trap by keeping *total* params small enough that even fp32 AdamW fits without offloading.
3. **Rent a bigger GPU** (this document's main recommendation for Aviskaar-S/M/L — see §3/§4).

### 2.1. Aviskaar-XS / Aviskaar-XXS: no rented GPU required

Aviskaar-XS (1.34B total, 0.32B active) and Aviskaar-XXS (0.29B total, 0.11B active) exist
specifically to sidestep the MoE memory trap above by keeping total parameters small — no
optimizer offload, no rented GPU, no 8-bit optimizer library required:

| Variant | Total params | Weights+grads+optimizer, fp32 everywhere (worst case) | Weights(bf16)+grads(bf16)+optimizer(fp32) |
|---|---|---|---|
| Aviskaar-XXS | 0.29B | ~4.6 GB | ~3.5 GB |
| Aviskaar-XS | 1.34B | ~21.4 GB | ~16.1 GB |

Both fit comfortably within a **single Apple Silicon Mac with 48GB+ unified memory** (a Mac Mini or
MacBook Pro; verified on an M5 Pro/48GB machine — see §2.2) using plain full-precision AdamW, with
tens of gigabytes of headroom left for macOS, activations, and the data pipeline. This is the
recommended path if the goal is "train something real without renting a GPU," at the cost of
capacity and quality relative to Aviskaar-S/M/L.

### 2.2. Verified: training on Apple Silicon (MPS backend) — works, but slow as-is

Unlike the CUDA-only assumptions in §2's byte-cost table, Aviskaar's implementation is plain PyTorch
(no custom CUDA kernels, no FlashAttention-style fused ops), so it runs unmodified on PyTorch's MPS
(Metal Performance Shaders) backend — the same code path, just `--device mps` instead of `--device
cuda`. This was verified directly on an Apple M5 Pro / 48GB machine (PyTorch 2.12.1,
`torch.backends.mps.is_available()` → `True`): a real training run of Aviskaar-XS (fp32, context
length 512, batch size 4) completed real optimizer steps with cross-entropy loss dropping
10.97 → 9.64 and a clean checkpoint save.

\begin{tcolorbox}[colback=aviorange!8,colframe=aviorange,title=The honest throughput number]
That run measured \textasciitilde85 seconds/step at 2,048 tokens/step --- about \textbf{24
tokens/second}. Extrapolated, even the smallest "quick demo" token budget used elsewhere in this
document (0.5B tokens) would take on the order of \textbf{200+ days} at that rate. This is not a
memory problem (\S2.1 shows Aviskaar-XS fits with room to spare) --- it's a \emph{dispatch}
problem: \texttt{MoEFeedForward.forward} loops over experts in plain Python
(\texttt{pkg/llms\_from\_scratch/kimi\_k27\_mini.py}), and each expert call is a separate op
dispatched to the Metal queue. MPS's per-call dispatch overhead is markedly higher than CUDA's for
this pattern, so a MoE model with dozens of experts pays that cost dozens of times per layer, per
token batch.
\end{tcolorbox}

**Practical implication**: Apple Silicon training today is correctness-verified but only realistic
for what the smoke test actually is — validating that the wiring works, debugging locally, and
tiny-scale experiments (hundreds to low thousands of steps). For an actual "meaningful run" at
Aviskaar-XS/XXS scale, either accept the multi-week-plus timeline, or first optimize the MoE expert
dispatch (batched/vectorized expert computation instead of a Python loop — the same change would
also speed up every rented-GPU run in §4). Until that optimization lands, a rented GPU remains the
practical path for any training run beyond a local smoke test, even at Aviskaar-XS's small scale.

---

## 3. Cloud GPU pricing (RunPod, community cloud, checked July 2026)

| GPU | VRAM | $/hr | Peak bf16 TFLOPS (vendor spec) |
|---|---|---|---|
| RTX 4090 | 24 GB | $0.34 | 165 |
| A100 80GB | 80 GB | $1.39 | 312 |
| H100 80GB SXM5 | 80 GB | $3.29 | 990 |

Secure Cloud tiers on RunPod run roughly 2x these community prices for the same hardware.
RunPod bills per second (shown here as hourly-equivalent) and separately charges ~$0.10/GB/month
for persistent/network storage.

Only the A100 and H100 comfortably fit full-parameter training of any Aviskaar variant (see §2 table);
the RTX 4090's 24GB is only viable for Aviskaar-S with 8-bit-Adam optimizer offload and a small
batch/context, and is included here mainly as a cost-per-token-at-small-scale reference point.

---

## 4. Training time & cost estimates

**Method**: `training_FLOPs ≈ 6 × active_params × tokens` (standard forward+backward FLOPs
approximation). Sustained throughput = `peak_TFLOPS × MFU`, where **MFU (model FLOPs
utilization) is assumed at 30%** — a reasonable planning number for a custom (non-kernel-fused,
no FlashAttention-equivalent) training loop like the one in `ch08_kimi_k27_mini/`. Well-optimized
production training code can hit 40-55% MFU; a first working implementation is often lower. This
is the single biggest source of uncertainty in this document — see §5.

Three token budgets modeled per variant:

- **Quick demo** (0.5B tokens): sanity-check that loss/aux-loss/expert-routing behave correctly
  at real scale (this is what the earlier CPU smoke test validated at toy scale).
- **Meaningful mini-run** (5B tokens): enough for the model to show real signal — coherent
  short-range structure, not a converged model.
- **Chinchilla-optimal** (~20× active params, the standard dense-model compute-optimal ratio,
  applied here to active params as the FLOPs-equivalent parameter count for a sparse MoE): the
  token budget at which this architecture size stops being compute-starved.

### Aviskaar-S (active ≈ 0.93B)

| GPU | Quick demo (0.5B tok) | Meaningful run (5B tok) | Chinchilla-optimal (18.6B tok) |
|---|---|---|---|
| RTX 4090 | 15.7 hr / ~$5 | 156.6 hr / ~$53 | 582 hr / ~$198 |
| A100 80GB | 8.3 hr / ~$12 | 82.8 hr / ~$115 | 308 hr / **~$428** |
| H100 SXM | 2.6 hr / ~$9 | 26.1 hr / ~$86 | 97 hr / ~$319 |

### Aviskaar-M (active ≈ 1.09B)

| GPU | Quick demo (0.5B tok) | Meaningful run (5B tok) | Chinchilla-optimal (21.8B tok) |
|---|---|---|---|
| RTX 4090 | 18.4 hr / ~$6 | 183.5 hr / ~$62 | 800 hr / ~$272 |
| A100 80GB | 9.7 hr / ~$13 | 97.0 hr / ~$135 | 423 hr / ~$588 |
| H100 SXM | 3.1 hr / ~$10 | 30.6 hr / ~$101 | 133 hr / ~$439 |

### Aviskaar-L (active ≈ 1.53B)

| GPU | Quick demo (0.5B tok) | Meaningful run (5B tok) | Chinchilla-optimal (30.6B tok) |
|---|---|---|---|
| RTX 4090 | 25.8 hr / ~$9 | 257.6 hr / ~$88 | 1,576 hr / ~$536 |
| A100 80GB | 13.6 hr / ~$19 | 136.2 hr / ~$189 | 834 hr / **~$1,159** |
| H100 SXM | 4.3 hr / ~$14 | 42.9 hr / ~$141 | 263 hr / ~$864 |

### Recommendation

Start with **Aviskaar-S on an A100 80GB at the "meaningful run" tier**: ~83 hours, **~$115**. This is
cheap enough to be a low-stakes first real run, long enough to validate that the architecture
trains stably at scale (loss curve shape, aux-loss/expert-balance behavior, no numerical
instability at longer context / larger batch than the CPU smoke test covered). Only commit to a
Chinchilla-optimal run (~$300-1,200 depending on variant and GPU) once that checkpoint looks healthy.

---

## 5. Assumptions, sensitivities, and how to tighten this estimate

- **MFU = 30% is a planning assumption, not measured.** The actual value depends on kernel
  fusion, attention implementation (this repo's `MultiHeadLatentAttention` is plain PyTorch ops,
  not a fused kernel), MoE dispatch efficiency (this implementation loops over experts in Python —
  see `MoEFeedForward.forward` in `kimi_k27_mini.py` — which is simple and correct but not the
  fastest possible dispatch), and batch/context size. **Real MFU could plausibly be
  10-25% for this code as-is** (would roughly double-to-triple the time/cost figures above) or
  35-45% with straightforward optimization (fused SwiGLU, batched expert dispatch via
  `torch.index_add_` at larger batch sizes, `torch.compile`). Treat the numbers in §4 as
  order-of-magnitude, not quotes.
- **Chinchilla's 20x-tokens-per-active-param ratio is a dense-model heuristic**, applied here to
  MoE active params as an approximation; there's ongoing research on the "right" MoE scaling
  law, and the true compute-optimal ratio for this specific architecture/expert-count is unverified.
- **RunPod community-cloud pricing fluctuates** with spot availability; the numbers in §3 are a
  snapshot, not a quote — check `runpod.io/pricing` before committing spend.
- **Recommended first step to de-risk this whole estimate**: run ~200-500 steps on a rented A100
  at the target batch size/context length, measure actual wall-clock tokens/sec, and recompute
  §4's cost table with that real number instead of the 30% MFU assumption. At ~$1.39/hr this
  costs a few dollars and removes the single largest source of uncertainty here.

---

## 6. Checkpointing / resuming (already implemented)

`ch08_kimi_k27_mini/01_train_kimi_mini.py` supports:

- `--save-path <path> --save-every N` — periodic checkpoints (model + optimizer + step count),
  not just a final save. Essential for a multi-hundred-hour rented-GPU run where a pod could be
  preempted or you want to pause and resume across billing sessions.
- `--resume-from <path>` — reloads model weights, AdamW optimizer state (momentum/variance), and
  the exact `global_step`/`tokens_seen` counters, so the cosine LR schedule continues from where
  it left off rather than restarting.

Verified with a real save → resume round-trip (see conversation history): trained 4 steps, saved,
resumed, correctly continued from step 4 with the right learning rate.

**Not possible**: warm-starting from the real Kimi K2.7's released weights. The mini architecture's
hidden size (2048-2304 vs 7168), expert count (48-64 vs 384), and head dimensions are all
deliberately different, so there is no direct weight transplant — only checkpoints produced by
this repo's own training script are resumable.

---

## 7. Training at extreme context lengths (128K for XXS/XS/S, 256K for M/L) — memory-blocked, not cost-blocked

This is a different question from everything above: **the blocker at these context lengths isn't
dollars, it's that the current attention implementation cannot run at that length on any single GPU
that exists, regardless of budget.** M and L are evaluated at 256K specifically because that's the
full-scale Kimi K2.7's own served context length (§ full spec) — the natural "match the original"
target for the two largest mini presets.

### 7.1. Why: quadratic attention memory

`MultiHeadLatentAttention.forward` (`pkg/llms_from_scratch/kimi_k27_mini.py`) computes attention the
plain way — `queries @ keys.transpose(2,3)`, materializing the full `[batch, n_heads, seq_len,
seq_len]` post-softmax score matrix — rather than a FlashAttention-style fused kernel that never
builds that matrix explicitly. PyTorch's autograd must retain that matrix for the backward pass, so
memory scales with the **square** of context length.

All five variants share the same per-head attention dimensions (`qk_nope_head_dim=64`,
`qk_rope_head_dim=32`, `v_head_dim=64`) — only layer count and head count differ, which is what
drives the difference in memory below.

\begin{tcolorbox}[colback=aviorange!8,colframe=aviorange,title={Attention-matrix memory alone (batch=1)}]
\small
\begin{tabular}{lrrrr}
\textbf{Variant} & \textbf{Context} & \textbf{No ckpt.\ (bf16)} & \textbf{No ckpt.\ (fp32)} & \textbf{Full ckpt.\ (bf16)} \\
\hline
Aviskaar-XXS (14L, 7H)  & 128K & 3,211 GB   & 6,423 GB   & 229 GB \\
Aviskaar-XS (18L, 12H)  & 128K & 7,078 GB   & 14,156 GB  & 393 GB \\
Aviskaar-S (20L, 16H)   & 128K & 10,486 GB  & 20,972 GB  & 524 GB \\
Aviskaar-M (24L, 16H)   & 256K & 50,332 GB  & 100,663 GB & 2,097 GB \\
Aviskaar-L (26L, 18H)   & 256K & 61,342 GB  & 122,683 GB & 2,359 GB \\
\end{tabular}
\end{tcolorbox}

"Full ckpt." is the *best case* — only the single largest layer's attention matrix held in memory at
once, everything else recomputed during backward. **Even that best case (229 GB to 2.36 TB) exceeds
every commercially available single GPU today** (H100 = 80GB, H200 = 141GB) — and by the time you
reach M/L at 256K, it exceeds what's plausible even across a modest multi-GPU node. Doubling context
length quadruples this memory cost, which is why M/L at 256K (61-123 TB uncompressed) look so much
larger than XXS/XS/S at 128K — it's the combination of 2x the context *and* more layers/heads.

### 7.2. What would actually fix this

Replace the manual `Q @ K^T` / mask / softmax / `@ V` sequence in `MultiHeadLatentAttention` with
`torch.nn.functional.scaled_dot_product_attention` — PyTorch's built-in op, which dispatches to a
memory-efficient/flash kernel on both CUDA and MPS automatically. That turns attention memory from
**O(seq_len²)** into **O(seq_len)**, which is what makes long-context training possible at all. No
custom CUDA kernel authoring required, but it is a real code change to this repo, not a
configuration flag — not yet implemented as of this document. Even with this fix, M/L at 256K would
still need real multi-GPU sequence-parallelism (ring attention) to keep the *linear* KV-cache memory
manageable at that length; XXS/XS/S at 128K are the more realistic single-GPU targets even post-fix.

### 7.3. Compute-only cost, assuming that fix exists

If the O(seq_len²) memory problem is solved, the remaining cost is compute (FLOPs), which at these
lengths is dominated by the attention term rather than the linear-in-length FFN/MoE term — and it is
comparatively cheap for the smaller presets, because these models are small:

| Variant | Context | Steps | Tokens | Time (A100 80GB, 30% MFU) | Cost |
|---|---|---|---|---|---|
| Aviskaar-XXS | 128K | 1,000 | 128M | 4.8 hours | ~$6.69 |
| Aviskaar-XS | 128K | 1,000 | 128M | 10.8 hours | ~$15.02 |
| Aviskaar-S | 128K | 1,000 | 128M | 17.1 hours | ~$23.71 |
| Aviskaar-M | 256K | 1,000 | 256M | 76.7 hours | ~$106.57 |
| Aviskaar-L | 256K | 1,000 | 256M | 94.4 hours | ~$131.15 |

M/L's compute cost roughly doubles again relative to a naive S-at-128K extrapolation — both from
2x the context length and from being the two largest presets.

### 7.4. One more honest caveat: YaRN scaling range

Every Aviskaar preset's YaRN configuration is tuned for a modest context extension (2-8x its native
length). Reaching 128K (XXS/XS/S) would require a ~62-125x extension factor; reaching 256K (M/L)
would require a **~250x extension factor** — both well beyond even the full-scale Kimi K2.7's own
64x (256K served from a 4K native length, at 61B active parameters). Context coherence at these
extension ratios, especially 250x on a sub-2B-active mini model, is a separate, unresolved question
even after the memory and compute problems above are solved — likely the harder problem in practice.

**Bottom line**: extreme context length at any Aviskaar size needs an attention-implementation
change first (§7.2), and for M/L at 256K, real multi-GPU infrastructure on top of that — neither is
purchasable by simply renting a bigger or more expensive single GPU.
