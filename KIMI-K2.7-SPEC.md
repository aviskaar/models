# Kimi K2.7 — Model Specification

> **Source**: [moonshotai/Kimi-K2.7-Code](https://huggingface.co/moonshotai/Kimi-K2.7-Code) on HuggingFace
> **Family**: DeepSeekV3 (GLM-4 / Kimi K2 architectural family)
> **Type**: Autoregressive decoder with MoE, Grouped-Query Attention, QLoRA-decomposed attention

---

## 1. Architecture Overview

| Aspect | Value |
|---|---|
| Model type | Causal language model (decoder-only) |
| Base architecture | DeepSeek V3 / Kimi K2 family with QLoRA decomposition |
| Hidden size ($d_{\text{model}}$) | **7,168** |
| FFN intermediate dim (dense) | **18,432** |
| FFN intermediate dim (MoE) | **2,048** per expert |
| Number of layers | **61** (all MoE — no alternating dense layers) |
| Attention heads | **64** |
| Attention type | **Grouped-Query Attention (GQA)** |
| Max context length | **262,144** (256K tokens) |
| RoPE base ($\theta$) | **50,000** |
| RoPE scaling | **YARN** (`beta_fast=32`, `beta_slow=1`, `factor=64`) |
| Vocabulary size | **163,840** |
| Norm type | **RMSNorm** ($\epsilon$ = 1e-5) |
| Activation | **SiLU / SwiGLU** (`hidden_act: silu`) |
| Weight tying | **No** (separate `lm_head.weight`) |
| QK bias | **False** |

---

## 2. Advanced Architecture Details

### 2.1 QLoRA- decomposed Attention Heads

Kimi K2.7 uses a sophisticated low-rank decomposition on the query projection, splitting each attention head into three sub-dimensions:

| Sub-dimension | Size | Purpose |
|---|---|---|
| $d_{\text{no-pe}}$ (non-positional) | **128** | Absolute-position-aware queries via a low-rank projector of rank **1,536** |
| $d_{\text{k-rope}}$ (key with RoPE) | **64** | Standard rotary-embedded keys |
| $d_v$ (values) | **128** | Full-dimensional values |

This means each attention head has an effective dimension of $128 + 64 + 128 = 320$. The Q projection uses a LoRA decomposition:

$$W_{\text{Q}} \in \mathbb{R}^{7168 \times (320 \times 64)} \approx A \cdot B$$

where $A \in \mathbb{R}^{7168 \times 1536}$ and $B \in \mathbb{R}^{1536 \times 20480}$ ($20480 = 320 \times 64$).

The key projection is similarly compressed via KV LoRA:
$$W_{\text{KV}} \in \mathbb{R}^{7168 \times (512 + 128)} \approx A_{\text{KV}} \cdot B_{\text{KV}}$$

where the rank is **512** and the output is the concatenation of keys (projected to 512, then split for no-pe / rope) and values (projected to 128).

> **Practical note**: For training from scratch, this full QLoRA decomposition can be simplified. A standard low-rank query projection with separate absolute and rotary key projections is sufficient.

### 2.2 Mixture of Experts (MoE)

| Parameter | Value |
|---|---|
| Total routed experts | **384** |
| Experts per token | **8** (selected via top-$k$ gating) |
| Shared experts per layer | **1** (always active) |
| MoE layer frequency | **Every layer** (`moe_layer_freq=1`) |
| Routing scaling factor | **2.827** |
| Scoring function | **sigmoid** |
| Top-K method | **noaux_tc** (noise-auxiliary-loss with top-$k$ selection) |
| Group structure | 8 groups, top-4 groups per token |
| norm_topk_prob | True |

All 61 transformer layers use MoE — there are no dense feed-forward layers.

### 2.3 KV Cache Compression

The key-value projections use a compressed latent rank of **512**, meaning the effective KV cache is:

$$\text{KV cache per layer} = 2 \times 64 \times 256K \times 512 \times 2 \text{ bytes} \approx 34 \text{ GB for bfloat16 at full context}$$

Without compression this would be $2 \times 64 \times 256K \times 128 \times 2 \approx 4.2$ TB per layer, so the KV rank compression is critical for inference.

---

## 3. Component Summary

### 3.1 Pre-Norm Architecture

Following DeepSeekV3's pre-Norm design (RMSNorm before each sub-layer):

```
x ──→ RMSNorm ──→ GQA / MoE ──→ + ──→ RMSNorm ──→ MoE (dense or routed) ──→ +
         ↑                                       │
         └────── residual shortcut ───────────────┘
```

Each `TransformerBlock` contains:
1. **Input RMSNorm** ($\epsilon$ = 1e-5)
2. **Grouped-Query Attention** with QLoRA decomposition + RoPE
3. **SwitchFF / MoE Feed-Forward** (8 of 384 experts routed + 1 shared expert)
4. **Post-RMSNorm**

### 3.2 Feed-Forward

Each expert's FFN uses a SwiGLU variant:

$$\text{FFN}(x; W_1, W_2, W_3) = \text{SiLU}(xW_1) \otimes (xW_2)W_3 + xW_{\text{shared}}$$

Where the shared expert's output is added to the routed expert output.

- Dense FFN up-proj: $7168 \rightarrow 18432$
- MoE expert up-proj: each expert $7168 \rightarrow 2048$
- Down-proj: back to $7168$

### 3.3 Rotary Positional Embedding (RoPE)

- **$\theta = 50,000$** (larger than the standard 10,000 — likely for code's longer dependencies)
- **YARN scaling**: `beta_fast=32`, `beta_slow=1`, `factor=64`, `original_max_position_embeddings=4096`
- Supports up to **256K** context window (64× the original 4K training length)
- Two-style RoPE: split-halves for no-pe dimensions, interleaved for rope dimensions

---

## 4. Training Objectives

### 4.1 Pretraining

- **Objective**: Next-token prediction (causal LM / autoregressive language modeling)
- **Loss**: Cross-entropy over the 163,840-token vocabulary
- **Expected data**: Massive web corpus + programming code corpus (GitHub Common Crawl equivalents)
- **Training tokens**: Estimated $2 \times 10^{14}$ to $5 \times 10^{14}$ tokens (given 61-layer, 7K-dim MoE scale)

### 4.2 Instruction Finetuning / SFT

- Supervised finetuning on instruction-response pairs
- Likely uses ChatML-style format with special tokens (`<|im_start|>`, `<|im_end|>`)
- The model's architecture supports both thinking/reasoning tags and standard conversational turns

### 4.3 Preference Optimization (DPO / GRPO)

Based on the DeepSeekV3 family lineage:
- Rejection sampling for preference data construction
- Likely DPO or RLHF post-training for alignment
- The repo's config includes `aux_loss_alpha=0.001` for MoE load balancing

---

## 5. Parameter Budget

| Component | Parameters (approx.) |
|---|---|
| Embedding / lm_head | $2 \times 163840 \times 7168 \approx 2.35$B |
| Dense FFN (per layer) | $4 \times 7168 \times 18432 \approx 529$M |
| MoE FFN (per expert, per layer) | $4 \times 7168 \times 2048 \approx 58.7$M |
| Attention (QLoRA Q + K + V) | $\approx 55$M per layer |
| Dense FFN per layer | $\approx 529$M |
| **Total active per layer** | $\approx 619$M |
| **Total MoE params (all 384 experts)** | $384 \times 58.7\text{M} \approx 22.5$B |
| **Total model parameters** | $\approx 230$B (with 8 active per token) |

> **Active parameters per forward pass**: $61 \times (529\text{M dense} + 8 \times 58.7\text{M experts}) \approx 61 \times 998\text{M} \approx 61$B active

---

## 6. Comparison: Kimi K2.7 vs Llama 3 vs Qwen3 (repo context)

| | Kimi K2.7 | Llama 3.2 1B/3B | Qwen3 0.6B / 14B |
|---|---|---|---|
| Architecture | DeepSeekV3 + QLoRA | GQA decoder | Decoder + GQA MoE |
| Layers | 61 (all MoE) | 16 / 28 | 28-64 |
| Hidden dim | 7,168 | 2,048 / 3,072 | 1,024-5,120 |
| Attention heads | 64 | 32 / 24 | 16-64 |
| MoE | Yes (384 experts) | No | Yes (optional) |
| Context window | 256K | 128K | 262K (MoE) / 40K |
| Norm | RMSNorm | RMSNorm | RMSNorm |
| FFN | SwiGLU | SwiGLU | SwiGLU |

---

## 7. Design Decisions for This Repo

Based on the Kimi K2.7 spec and the existing repo structure, we will:

1. **Adopt a simplified QLoRA attention** — full LoRA decomposition is complex; we'll start with a standard GQA + rotary approach matching Qwen3's pattern, then add QLoRA as an optional feature
2. **All layers are MoE** — but for training from scratch on available hardware, we may use a hybrid: first 10 layers dense, remaining MoE (migrating to the `first_k_dense_replace` config which defaults to 3)
3. **SwiGLU FFN** with SiLU activation — already implemented in `qwen3.py`
4. **RMSNorm** — already implemented in both `qwen3.py` and `llama3.py`
5. **GQA** — already implemented in both `qwen3.py` and `llama3.py`
6. **Context length 256K** — this will require efficient KV-cache management; we'll leverage the existing `kv_cache/` submodule patterns
