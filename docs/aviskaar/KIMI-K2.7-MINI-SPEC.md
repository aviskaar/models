# Aviskaar Models — Model Specification

> **Goal**: Same architectural family as `KIMI-K2.7-SPEC.md` (DeepSeekV3 / Kimi K2.7 lineage — QLoRA-decomposed
> GQA + YaRN RoPE + sparse MoE with a shared expert), scaled down to a size trainable from scratch on
> commodity hardware (single node, 1-8 consumer/prosumer GPUs).
>
> **Aviskaar is a family of code-focused language models** — the source architecture is
> `Kimi-K2.7-Code`, and that coding specialization is why the three sizes are named
> **Aviskaar-S**, **Aviskaar-M**, and **Aviskaar-L**.
>
> This is **not** a distillation or pruning of the real Kimi K2.7 weights — it is a fresh architecture
> definition at reduced width/depth/expert-count that preserves every structural idea from the full model.

---

## 0. Why scale it this way

The full Kimi K2.7 is 230B total / 61B active params — untrainable outside a large cluster. To keep the
*shape* of the architecture (QLoRA attention decomposition, per-layer sparse MoE routing with a shared
expert, YaRN-scaled RoPE) while making it trainable, we shrink four independent knobs:

| Knob | Full Kimi K2.7 | Mini | Effect |
|---|---|---|---|
| Hidden size $d_{\text{model}}$ | 7,168 | 2,048 – 2,304 | ~3.3x narrower |
| Layers | 61 | 20 – 26 | ~2.5x shallower |
| Routed experts | 384 | 48 – 60 | ~7x fewer experts |
| Vocab size | 163,840 | 32,000 | smaller tokenizer (Llama2-style) |

Experts-per-token (top-k=6 vs 8), shared-expert count (1), and the QLoRA/YaRN *mechanism* stay identical —
only the widths shrink. This keeps the MoE sparsity ratio (active/total ≈ 0.2–0.25) in the same regime as
the original (61B/230B ≈ 0.27), so training dynamics and routing behavior should qualitatively transfer.

---

## 1. Size Variants

Five presets, all sharing the same code path (`pkg/llms_from_scratch/kimi_k27_mini.py`), differing only in
`KIMI_K27_MINI_CONFIG` values. All parameter counts below are *measured* (real `KimiK27MiniModel`
instantiation), not the back-of-envelope estimate used elsewhere in this document.

| Variant | Total params | Active params/fwd pass | Hidden | Layers | Experts (routed) | Top-k | Context | Target hardware |
|---|---|---|---|---|---|---|---|---|
| **Aviskaar-XXS** | **0.29B** | 0.11B | 896 | 14 (2 dense + 12 MoE) | 24 | 2 | 2,048 | Any laptop CPU/GPU — wiring-check scale |
| **Aviskaar-XS** | **1.34B** | 0.32B | 1,536 | 18 (2 dense + 16 MoE) | 40 | 4 | 4,096 | Single 48-64GB unified-memory machine (Apple Silicon Mac Mini/MacBook Pro), no optimizer offload needed |
| **Aviskaar-S** | **~3.74B** | ~0.93B | 2,048 | 20 (2 dense + 18 MoE) | 60 | 6 | 8,192 | Single 24GB+ GPU (offloaded optimizer) or rented 80GB-class GPU |
| **Aviskaar-M** | **~4.80B** | ~1.09B | 2,048 | 24 (2 dense + 22 MoE) | 64 | 6 | 8,192 | Rented 80GB-class GPU |
| **Aviskaar-L** | **~6.41B** | ~1.53B | 2,304 | 26 (2 dense + 24 MoE) | 56 | 6 | 8,192 | Rented 80GB-class GPU |

Recommendation: start with **Aviskaar-XXS** to validate the training loop end-to-end in seconds per
step, move to **Aviskaar-XS** for a real (if modest) trained model on a single Apple Silicon machine
with no rented compute at all, then to **Aviskaar-S/M/L** on rented GPU hardware once the architecture
and data pipeline are validated.

---

## 2. Architecture Overview (applies to all variants)

| Aspect | Value |
|---|---|
| Model type | Causal language model (decoder-only) |
| Base architecture | DeepSeek V3 / Kimi K2 family with QLoRA decomposition (same as full spec, scaled) |
| Number of dense layers (`first_k_dense_replace`) | **2** (first 2 layers use a plain SwiGLU FFN, no MoE — mirrors the real model's `first_k_dense_replace` pattern) |
| Remaining layers | **All MoE** |
| Attention heads | 16 (Aviskaar-S/M) / 18 (Aviskaar-L) |
| Attention type | Grouped-Query Attention with QLoRA decomposition (same mechanism as full spec §2.1) |
| Max context length | **8,192** (vs 256K) — a curriculum target, not a hard ceiling; YaRN factor scaled accordingly |
| RoPE base ($\theta$) | 50,000 (unchanged) |
| RoPE scaling | YaRN, `beta_fast=32`, `beta_slow=1`, `factor=8` (down from 64), `orig_ctx=1024` (down from 4096) |
| Vocabulary size | 32,000 (Llama2/Mistral-style tokenizer — swap for repo's existing tokenizer) |
| Norm type | RMSNorm ($\epsilon$ = 1e-5) |
| Activation | SiLU / SwiGLU |
| Weight tying | No (mirrors full spec) |

---

## 3. QLoRA Attention — scaled decomposition

Same three-way head split as the full model, scaled proportionally:

| Sub-dimension | Full Kimi K2.7 | Mini |
|---|---|---|
| $d_{\text{no-pe}}$ | 128 | **64** |
| $d_{\text{k-rope}}$ | 64 | **32** |
| $d_v$ | 128 | **64** |
| Effective head dim | 320 | **160** |
| Q LoRA rank | 1,536 | **384** |
| KV LoRA rank | 512 | **128** |

$$W_Q \in \mathbb{R}^{d_{\text{model}} \times (160 \times n_{\text{heads}})} \approx A \cdot B,\quad A \in \mathbb{R}^{d_{\text{model}} \times 384}, B \in \mathbb{R}^{384 \times (160 n_h)}$$

$$W_{KV} \in \mathbb{R}^{d_{\text{model}} \times (128 + 64)} \approx A_{KV} \cdot B_{KV},\quad \text{rank } 128$$

KV cache compression benefit still applies at this scale: 128-dim latent vs. 160-dim uncompressed is a
smaller win than the full model's 512-vs-320, but the code path is identical — this validates the
mechanism before it matters at scale.

---

## 4. Mixture of Experts — scaled routing

| Parameter | Full Kimi K2.7 | Aviskaar-S | Aviskaar-M | Aviskaar-L |
|---|---|---|---|---|
| Routed experts | 384 | 48→**60** | 64 | 56 |
| Experts per token | 8 | 6 | 6 | 6 |
| Shared experts | 1 | 1 | 1 | 1 |
| Expert FFN intermediate | 2,048 | 512 | 512 | 640 |
| Routing scaling factor | 2.827 | 2.827 (unchanged) | 2.827 | 2.827 |
| Scoring function | sigmoid | sigmoid | sigmoid | sigmoid |
| Top-k method | noaux_tc | noaux_tc | noaux_tc | noaux_tc |
| norm_topk_prob | True | True | True | True |

Sparsity ratio (experts_per_tok / n_routed_experts): full = 8/384 = 2.1%, Mini = 6/60 = 10%. The mini variant
is intentionally *less* sparse per-layer (fewer total experts means each carries more load) — this is a
deliberate trade-off to keep the "no expert starvation" property testable with much less training data.

---

## 5. Parameter Budget Detail (Aviskaar-M, the recommended default)

| Component | Params |
|---|---|
| Embedding + lm_head (untied) | 2 × 32,000 × 2,048 ≈ 131M |
| Attention (QLoRA, per layer, ≈4d² estimate) | ≈16.8M |
| Dense FFN layer (×2 layers) | ≈33.8M each → 67.6M total |
| MoE layer, all 64 experts + shared (×22 layers) | ≈221M each → 4.86B total |
| **Total** | **≈5.1B** |
| **Active per forward pass** (2 dense + 22×(attn + 6 experts + shared)) | **≈1.09B** |

This puts Aviskaar-M in the same active/total ratio neighborhood as models like DeepSeek-MoE-16B (2.8B active)
and Qwen3-30B-A3B, which is the intended regime — a genuinely sparse MoE, not a MoE-in-name-only.

---

## 6. What's preserved vs. simplified from the full spec

**Preserved (same mechanism, just narrower):**
- QLoRA low-rank Q and KV decomposition
- Split no-pe / rope head dimensions
- YaRN RoPE scaling
- Sigmoid-scored, `noaux_tc` top-k MoE routing with shared expert
- Pre-norm RMSNorm transformer block structure
- `first_k_dense_replace=2` dense-layer prefix

**Simplified for trainability at this scale:**
- Context length: 8,192 curriculum target instead of 256K (YaRN factor/orig_ctx scaled to match)
- Vocab: 32,000 instead of 163,840 (smaller tokenizer keeps embedding params from dominating a 4-7B budget)
- Expert count: tens instead of hundreds (keeps per-expert batch size reasonable at small-scale pretraining)
- No group-restricted routing (8 groups / top-4 groups in the full model) — plain top-k over all experts,
  since group routing exists mainly to bound cross-device communication at 384-expert scale, which is moot
  for a 48-60 expert model that fits on one device
