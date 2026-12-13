# Aviskaar Models — Implementation Plan

> **Goal**: Implement the scaled-down architecture from `KIMI-K2.7-MINI-SPEC.md` — same QLoRA-attention +
> YaRN RoPE + sparse-MoE-with-shared-expert design as full Kimi K2.7, at a 4-7B parameter budget that's
> actually trainable from scratch in this repo.
>
> **Aviskaar-XXS/XS/S/M/L** are code-focused language models (the source architecture, Kimi-K2.7-Code, is
> itself a coding model — Aviskaar inherits that specialization at mini scale).
>
> Reuses as much of `KIMI-K2.7-PLAN.md`'s phase structure as possible; diverges where mini-specific scale
> lets us skip infra (e.g. no distributed KV-cache sharding needed at 8K context).

---

## Phase 0: Design (Done)

| Task | Status |
|---|---|
| Read full `KIMI-K2.7-SPEC.md` / `KIMI-K2.7-PLAN.md` | Done |
| Derive parameter budget for 3 rented-GPU size variants (Aviskaar-S/M/L) | Done |
| Derive parameter budget for 2 local-hardware size variants (Aviskaar-XXS/XS, sized for a single 48-64GB Apple Silicon machine or a laptop CPU) | Done |
| Write `KIMI-K2.7-MINI-SPEC.md` | Done |

---

## Phase 1: Foundation — Base Architecture

### 1.1 Create `pkg/llms_from_scratch/kimi_k27_mini.py`

Same module shape as the full-size plan's `kimi_k27.py`, parameterized by a `KIMI_K27_MINI_CONFIG` dict with
three presets (`av_s`, `av_m`, `av_l`) matching the spec table.

```
kimi_k27_mini.py
├── KIMI_K27_MINI_CONFIGS = {"av_s": {...}, "av_m": {...}, "av_l": {...}}
├── KimiK27MiniModel(nn.Module)
│   ├── tok_emb            # nn.Embedding(32000, hidden)
│   ├── trf_blocks          # ModuleList[n_layers], first `first_k_dense_replace` are dense
│   ├── final_norm          # RMSNorm
│   └── out_head            # Linear(hidden, 32000, bias=False)
├── TransformerBlock(is_moe: bool)
│   ├── att                 # QLoRAGroupedQueryAttention
│   ├── ff                  # FeedForward (dense) or MoEFeedForward (routed)
│   ├── norm1 / norm2       # RMSNorm
├── QLoRAGroupedQueryAttention
│   ├── q_lora_A / q_lora_B         # rank 384
│   ├── kv_lora_A / kv_lora_B       # rank 128
│   ├── q_norm / k_norm             # RMSNorm per head-dim
│   └── split into no_pe(64) / rope(32) / value(64)
├── FeedForward              # SwiGLU, used for dense layers + as expert body + shared expert
├── MoEFeedForward
│   ├── gate                 # Linear(hidden, n_routed_experts), sigmoid scoring
│   ├── experts               # ModuleList[n_routed_experts] of FeedForward
│   └── shared_expert          # single FeedForward, always active
├── RMSNorm                   # reuse from qwen3.py
├── compute_yarn_rope_params()  # factor=8, orig_ctx=1024 (mini-scaled)
├── apply_rope()
└── load_weights_into_kimi_mini()   # only relevant if importing partial weights later; else init from scratch
```

**Key implementation note**: build this by copying `kimi_k27.py`'s Phase-1/2/3 designs directly (same
mechanism, different constants) rather than re-deriving them — the mini spec's §3/§4 tables give the exact
substitutions.

### 1.2 `KIMI_K27_MINI_CONFIGS["av_s"]` (recommended starting point)

```python
{
    "vocab_size": 32000,
    "hidden_size": 2048,
    "n_layers": 20,
    "first_k_dense_replace": 2,
    "n_heads": 16,
    "head_dim_no_pe": 64,
    "head_dim_rope": 32,
    "head_dim_v": 64,
    "q_lora_rank": 384,
    "kv_lora_rank": 128,
    "dense_ffn_intermediate": 5504,
    "n_routed_experts": 60,
    "num_experts_per_tok": 6,
    "moe_expert_intermediate": 512,
    "routed_scaling_factor": 2.827,
    "scoring_func": "sigmoid",
    "norm_topk_prob": True,
    "context_length": 8192,
    "rope_theta": 50000,
    "yarn_factor": 8,
    "yarn_orig_ctx": 1024,
    "yarn_beta_fast": 32,
    "yarn_beta_slow": 1,
    "rms_norm_eps": 1e-5,
}
```

### 1.3 Create `tests/test_kimi_k27_mini.py`

```python
# - Model instantiation for all 3 presets (av_s / av_m / av_l)
# - Forward pass shape check (batch, seq_len) -> (batch, seq_len, vocab_size)
# - Parameter count assertion within 10% of spec's budget table (4.0B / 5.1B / 6.8B)
# - Active-parameter estimate (count only chosen experts) within 10% of spec (0.93B / 1.09B / 1.53B)
```

### 1.4 Update `__init__.py`

```python
from .kimi_k27_mini import KimiK27MiniModel, KIMI_K27_MINI_CONFIGS
```

---

## Phase 2: QLoRA Attention + YaRN RoPE (mini scale)

Directly reuses full-plan Phase 2 design, substituting mini dims:

- Q LoRA: $A \in \mathbb{R}^{2048 \times 384}$, $B \in \mathbb{R}^{384 \times (160 \times n_h)}$
- KV LoRA: $A_{KV} \in \mathbb{R}^{2048 \times 128}$, $B_{KV} \in \mathbb{R}^{128 \times (64+32)}$ per group
- YaRN params scaled: `factor=8`, `orig_ctx=1024` (so 8K context = 8x the 1K "native" training length,
  same *ratio* as full model's 256K = 64x 4K)

### 2.1 Tests

- Verify no-pe branch has zero rotary contribution (gradient/activation check)
- Verify rope branch changes under position shift, no-pe branch doesn't
- Verify KV-cache tensor uses compressed rank-128 dim, not the uncompressed 96 (64+32)

---

## Phase 3: MoE Layer (mini scale)

Same `MoEFeedForward` design as full plan Phase 3.1, with `n_routed_experts` / `num_experts_per_tok` /
`moe_expert_intermediate` read from config instead of hardcoded 384/8/2048. Sigmoid scoring + shared expert
+ `routed_scaling_factor` unchanged.

### 3.1 Tests

- Routing selects exactly `num_experts_per_tok` experts per token
- Shared expert always contributes
- Over a large-enough synthetic batch, all `n_routed_experts` get selected at least once (starvation check)
- Parameter count of `MoEFeedForward` alone matches spec's per-layer MoE budget (~221M for av_m)

---

## Phase 4: Training Infrastructure

### 4.1 Create `ch08_kimi_k27_mini/01_train_kimi_mini.py`

Unlike the full-model plan (which assumed multi-node), this is sized for **single-GPU or single-node
multi-GPU** training:

```python
# - Preset selection via CLI flag: --variant av_s|av_m|av_l
# - bf16 mixed precision
# - Gradient accumulation to reach effective batch size 256-512
# - Aux loss tracking (load-balancing loss, alpha=0.001, same as full spec)
# - Standard cosine LR schedule, no curriculum context-length ramp needed at 8K
```

### 4.2 Training config

| Parameter | Suggested Value |
|---|---|
| `context_length` | 2,048 → 8,192 (short curriculum, 2 stages only) |
| `batch_size` | 8-16 per GPU, grad accumulation to 256+ effective |
| `learning_rate` | 3e-4 max, cosine anneal |
| `warmup_ratio` | 0.02 |
| `weight_decay` | 0.1 |
| `beta1/beta2` | 0.9 / 0.95 |
| `max_norm` | 1.0 |
| `aux_loss_alpha` | 0.001 (unchanged from full spec) |

### 4.3 Utility scripts

- `compute_flops.py` — reuse full-plan design, parameterized by preset
- `memory_estimation.py` — should show Aviskaar-S fits in <24GB VRAM at bf16 with Adam (no offload needed)

---

## Phase 5: Integration Tests & Benchmarking

### 5.1 Architecture sanity

Forward-pass numerical stability check (no NaN/Inf) across all 3 presets at max context length.

### 5.2 Training equivalence test

Small pretraining run (few thousand steps) on a toy dataset (e.g. TinyStories or a code subset), compare
loss curve shape against `GPTModel` (ch05) and `Qwen3Model` baselines already in the repo — confirms the
QLoRA + MoE mechanism doesn't introduce pathological training dynamics at small scale.

### 5.3 Expert utilization benchmark

Plot expert selection histogram over a validation set — flag if `norm_topk_prob` + `routed_scaling_factor`
combination causes expert collapse (a handful of experts absorbing most traffic), since this is more likely
to appear at mini-scale (60 experts, less redundancy) than at full-scale (384 experts).

---

## Files to Create

| File | Purpose | Phase |
|---|---|---|
| `pkg/llms_from_scratch/kimi_k27_mini.py` | Core mini model + QLoRA attention + MoE | 1, 2, 3 |
| `tests/test_kimi_k27_mini.py` | Unit tests for all components + param-count assertions | 1, 2, 3 |
| `ch08_kimi_k27_mini/01_train_kimi_mini.py` | Pretraining script, all 3 presets | 4 |
| `ch08_kimi_k27_mini/02_generate.py` | Inference/generation script | 4 |
| `KIMI-K2.7-MINI-SPEC.md` | Model specification | — (Done) |
| `KIMI-K2.7-MINI-PLAN.md` | This plan | — |

## Files to Modify

| File | Change | Phase |
|---|---|---|
| `pkg/llms_from_scratch/__init__.py` | Add import for `KimiK27MiniModel` + `KIMI_K27_MINI_CONFIGS` | 1 |

---

## Implementation Order

```
Phase 0: Design        ████████████████████ Mini spec derived from full Kimi K2.7 spec ✓
Phase 1: Foundation    ████████████████████→ kimi_k27_mini.py (dense-prefix + MoE tail)
Phase 2: Attention     ████████████████████→ QLoRA decomposition + YaRN RoPE at mini scale
Phase 3: MoE Layer     ████████████████████→ 48-64 expert routing, shared expert, sigmoid scoring
Phase 4: Training      ████████████████████→ Single-node pretraining script + configs
Phase 5: Validation    ████████████████████→ Tests, expert-utilization benchmark, loss-curve check
```

---

## Hardware Requirements (Aviskaar-S, recommended starting point)

| Operation | Memory (bf16) | Notes |
|---|---|---|
| Model weights | ~8 GB | 4.0B params × 2 bytes |
| Optimizer state (AdamW, fp32 moments) | ~32 GB | can reduce via 8-bit Adam or offload |
| KV cache (8K context, batch=1) | <1 GB | rank-128 compressed latent, per spec §3 |
| Forward pass (batch=8, seq=2K) | ~12-16 GB active | fits on a single 24GB consumer GPU |
| Training (batch=8-16, grad accum) | ~24-40 GB total | single high-memory GPU (A100 40GB/48GB workstation card) or 2x24GB with data parallel |

Aviskaar-M/L scale roughly linearly (+25% and +70% memory respectively over Aviskaar-S) — both still single-node
trainable, unlike the full model's multi-terabyte, multi-node requirement.
