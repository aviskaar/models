# Aviskaar (Aviskaar-S/M/L) — a from-scratch, trainable-scale reimplementation
# of the DeepSeekV3 / Kimi K2.7 architectural family (QLoRA-decomposed
# attention, a.k.a. Multi-Head Latent Attention, + YaRN-scaled RoPE +
# sigmoid-scored sparse MoE with a shared expert). Named after the source
# model's lineage, Kimi-K2.7-Code — these are code-focused language models,
# scaled down to a 4-7B parameter budget trainable from scratch on rented
# or single-node hardware, rather than a 230B-param cluster-only model.
#
# See docs/aviskaar/KIMI-K2.7-SPEC.md / docs/aviskaar/KIMI-K2.7-MINI-SPEC.md / docs/aviskaar/KIMI-K2.7-MINI-PLAN.md
# in the repo root for the full design rationale. This module intentionally
# mirrors the code shape of qwen3.py / llama3.py in this package.

import torch
import torch.nn as nn


# ~4.0B total / ~0.93B active params — recommended starting point (fits a
# single 24GB GPU in bf16).
KIMI_K27_MINI_CONFIG_AVISKAAR_S = {
    "vocab_size": 32_000,
    "emb_dim": 2048,
    "n_layers": 20,
    "first_k_dense_replace": 2,     # first N layers use dense SwiGLU FFN, not MoE
    "n_heads": 16,
    "qk_nope_head_dim": 64,         # non-positional ("no-pe") query/key sub-dim
    "qk_rope_head_dim": 32,         # rotary-embedded query/key sub-dim
    "v_head_dim": 64,               # value head dim
    "q_lora_rank": 384,
    "kv_lora_rank": 128,
    "dense_ffn_hidden_dim": 5504,
    "n_routed_experts": 60,
    "num_experts_per_tok": 6,
    "moe_expert_hidden_dim": 512,
    "routed_scaling_factor": 2.827,
    "norm_topk_prob": True,
    "aux_loss_alpha": 0.001,         # load-balancing auxiliary loss weight
    "context_length": 8192,
    "rope_base": 50_000.0,
    "rope_freq": {                  # YaRN scaling, mini-scaled (factor=8, orig_ctx=1024)
        "factor": 8.0,
        "original_context_length": 1024,
        "low_freq_factor": 1.0,
        "high_freq_factor": 32.0,
    },
    "rms_norm_eps": 1e-5,
    "dtype": torch.bfloat16,
}

# ~5.1B total / ~1.09B active params.
KIMI_K27_MINI_CONFIG_AVISKAAR_M = {
    **KIMI_K27_MINI_CONFIG_AVISKAAR_S,
    "n_layers": 24,
    "n_routed_experts": 64,
}

# ~6.8B total / ~1.53B active params.
KIMI_K27_MINI_CONFIG_AVISKAAR_L = {
    **KIMI_K27_MINI_CONFIG_AVISKAAR_S,
    "emb_dim": 2304,
    "n_layers": 26,
    "n_heads": 18,
    "dense_ffn_hidden_dim": 6144,
    "n_routed_experts": 56,
    "moe_expert_hidden_dim": 640,
}

# ~1.34B total / ~0.32B active params (measured) — sized to train
# full-parameter on a single machine with ~48-64GB of (unified or regular)
# memory, e.g. an Apple Silicon Mac Mini/MacBook Pro, with no optimizer
# offloading required. Narrower attention LoRA ranks and a shorter
# native/served context further shrink the budget versus just scaling down
# Aviskaar-S's expert count and depth alone.
KIMI_K27_MINI_CONFIG_AVISKAAR_XS = {
    **KIMI_K27_MINI_CONFIG_AVISKAAR_S,
    "emb_dim": 1536,
    "n_layers": 18,
    "n_heads": 12,
    "q_lora_rank": 256,
    "kv_lora_rank": 96,
    "dense_ffn_hidden_dim": 4096,
    "n_routed_experts": 40,
    "num_experts_per_tok": 4,
    "moe_expert_hidden_dim": 384,
    "context_length": 4096,
    "rope_freq": {                  # YaRN scaling, XS-scaled (factor=4, orig_ctx=1024)
        "factor": 4.0,
        "original_context_length": 1024,
        "low_freq_factor": 1.0,
        "high_freq_factor": 32.0,
    },
}

# ~0.3B total / ~0.14B active params (embedding-model scale) — small enough
# to iterate on a laptop CPU or a single consumer GPU in seconds per step;
# the "does the wiring work at all" size, or a base for downstream tasks
# closer to embedding-model scale than a generative coding assistant.
KIMI_K27_MINI_CONFIG_AVISKAAR_XXS = {
    **KIMI_K27_MINI_CONFIG_AVISKAAR_XS,
    "emb_dim": 896,
    "n_layers": 14,
    "n_heads": 7,
    "q_lora_rank": 128,
    "kv_lora_rank": 48,
    "dense_ffn_hidden_dim": 2432,
    "n_routed_experts": 24,
    "num_experts_per_tok": 2,
    "moe_expert_hidden_dim": 256,
    "context_length": 2048,
    "rope_freq": {                  # YaRN scaling, XXS-scaled (factor=2, orig_ctx=1024)
        "factor": 2.0,
        "original_context_length": 1024,
        "low_freq_factor": 1.0,
        "high_freq_factor": 32.0,
    },
}

KIMI_K27_MINI_CONFIGS = {
    "av_xxs": KIMI_K27_MINI_CONFIG_AVISKAAR_XXS,
    "av_xs": KIMI_K27_MINI_CONFIG_AVISKAAR_XS,
    "av_s": KIMI_K27_MINI_CONFIG_AVISKAAR_S,
    "av_m": KIMI_K27_MINI_CONFIG_AVISKAAR_M,
    "av_l": KIMI_K27_MINI_CONFIG_AVISKAAR_L,
}


class KimiK27MiniModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])
        self.trf_blocks = nn.ModuleList([
            TransformerBlock(cfg, is_moe=(i >= cfg["first_k_dense_replace"]))
            for i in range(cfg["n_layers"])
        ])
        self.final_norm = RMSNorm(cfg["emb_dim"], eps=cfg["rms_norm_eps"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])

        rope_head_dim = cfg["qk_rope_head_dim"]
        cos, sin = compute_rope_params(
            head_dim=rope_head_dim,
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"],
            freq_config=cfg["rope_freq"],
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, in_idx):
        x = self.tok_emb(in_idx)

        num_tokens = x.shape[1]
        mask = torch.triu(
            torch.ones(num_tokens, num_tokens, device=x.device, dtype=torch.bool), diagonal=1
        )

        for block in self.trf_blocks:
            x = block(x, mask, self.cos, self.sin)
        x = self.final_norm(x)
        logits = self.out_head(x.to(self.cfg["dtype"]))
        return logits


class TransformerBlock(nn.Module):
    def __init__(self, cfg, is_moe):
        super().__init__()
        self.att = MultiHeadLatentAttention(cfg)
        self.ff = MoEFeedForward(cfg) if is_moe else FeedForward(
            cfg["emb_dim"], cfg["dense_ffn_hidden_dim"], dtype=cfg["dtype"]
        )
        self.norm1 = RMSNorm(cfg["emb_dim"], eps=cfg["rms_norm_eps"])
        self.norm2 = RMSNorm(cfg["emb_dim"], eps=cfg["rms_norm_eps"])

    def forward(self, x, mask, cos, sin):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x, mask, cos, sin)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut

        return x


class FeedForward(nn.Module):
    """SwiGLU FFN, reused for dense layers, routed experts, and the shared expert."""

    def __init__(self, emb_dim, hidden_dim, dtype=None):
        super().__init__()
        self.fc1 = nn.Linear(emb_dim, hidden_dim, bias=False, dtype=dtype)
        self.fc2 = nn.Linear(emb_dim, hidden_dim, bias=False, dtype=dtype)
        self.fc3 = nn.Linear(hidden_dim, emb_dim, bias=False, dtype=dtype)

    def forward(self, x):
        x_fc1 = self.fc1(x)
        x_fc2 = self.fc2(x)
        x = nn.functional.silu(x_fc1) * x_fc2
        return self.fc3(x)


class MoEFeedForward(nn.Module):
    """Sigmoid-scored top-k routed MoE with an always-on shared expert.

    Mirrors the DeepSeekV3 / Kimi K2 routing style (scoring_func=sigmoid,
    norm_topk_prob, routed_scaling_factor) at reduced expert count.
    """

    def __init__(self, cfg):
        super().__init__()
        self.emb_dim = cfg["emb_dim"]
        self.n_routed_experts = cfg["n_routed_experts"]
        self.num_experts_per_tok = cfg["num_experts_per_tok"]
        self.norm_topk_prob = cfg["norm_topk_prob"]
        self.routed_scaling_factor = cfg["routed_scaling_factor"]
        self.aux_loss_alpha = cfg["aux_loss_alpha"]

        self.gate = nn.Linear(cfg["emb_dim"], self.n_routed_experts, bias=False, dtype=cfg["dtype"])
        self.experts = nn.ModuleList([
            FeedForward(cfg["emb_dim"], cfg["moe_expert_hidden_dim"], dtype=cfg["dtype"])
            for _ in range(self.n_routed_experts)
        ])
        self.shared_expert = FeedForward(cfg["emb_dim"], cfg["moe_expert_hidden_dim"], dtype=cfg["dtype"])

        # Populated on every forward() call; read by `collect_aux_loss()` after
        # a full model forward pass so the training loop can add it to the
        # main loss without changing this module's public return signature.
        self.last_aux_loss = None

    def forward(self, x):
        batch, seq_len, _ = x.shape
        x_flat = x.reshape(batch * seq_len, -1)

        scores = torch.sigmoid(self.gate(x_flat).float())  # (tokens, n_routed_experts)
        topk_scores, topk_indices = torch.topk(scores, self.num_experts_per_tok, dim=-1)
        if self.norm_topk_prob:
            topk_scores = topk_scores / (topk_scores.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = (topk_scores * self.routed_scaling_factor).to(x.dtype)

        self.last_aux_loss = self._load_balancing_loss(scores, topk_indices)

        out_flat = torch.zeros_like(x_flat)

        unique_experts = torch.unique(topk_indices)
        for expert_id_tensor in unique_experts:
            expert_id = int(expert_id_tensor.item())
            slot_mask = topk_indices == expert_id  # (tokens, num_experts_per_tok)
            token_mask = slot_mask.any(dim=-1)
            selected_idx = token_mask.nonzero(as_tuple=False).squeeze(-1)
            if selected_idx.numel() == 0:
                continue

            expert_out = self.experts[expert_id](x_flat.index_select(0, selected_idx))

            slot_indices = slot_mask[selected_idx].int().argmax(dim=-1, keepdim=True)
            selected_weights = torch.gather(
                topk_weights.index_select(0, selected_idx), dim=-1, index=slot_indices
            )
            out_flat.index_add_(0, selected_idx, expert_out * selected_weights)

        out_flat = out_flat + self.shared_expert(x_flat)
        return out_flat.reshape(batch, seq_len, self.emb_dim)

    def _load_balancing_loss(self, scores, topk_indices):
        """Switch-Transformer-style load-balancing auxiliary loss.

        f_i = fraction of tokens with expert i in their top-k selection.
        P_i = mean routing score assigned to expert i, over all tokens.
        loss = aux_loss_alpha * n_routed_experts * sum_i(f_i * P_i)
        """
        one_hot = torch.zeros_like(scores)
        one_hot.scatter_(1, topk_indices, 1.0)
        f = one_hot.mean(dim=0)          # (n_routed_experts,) fraction of tokens routed to each expert
        p = scores.mean(dim=0)           # (n_routed_experts,) mean routing score per expert
        return self.aux_loss_alpha * self.n_routed_experts * torch.sum(f * p)


def collect_aux_loss(model):
    """Sum the load-balancing aux loss tracked by every MoE layer in a forward pass.

    Call once per training step, right after `model(in_idx)`, and add the
    result to the cross-entropy loss before `.backward()`.
    """
    aux_loss = None
    for block in model.trf_blocks:
        if isinstance(block.ff, MoEFeedForward) and block.ff.last_aux_loss is not None:
            aux_loss = block.ff.last_aux_loss if aux_loss is None else aux_loss + block.ff.last_aux_loss
    return aux_loss


class MultiHeadLatentAttention(nn.Module):
    """QLoRA-decomposed attention (DeepSeekV3/Kimi-K2 "Multi-Head Latent
    Attention"): low-rank Q projection, low-rank joint KV projection with a
    RoPE sub-dimension shared across heads, and a separate non-positional
    ("no-pe") sub-dimension that is up-projected per head.
    """

    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg["n_heads"]
        self.qk_nope_head_dim = cfg["qk_nope_head_dim"]
        self.qk_rope_head_dim = cfg["qk_rope_head_dim"]
        self.v_head_dim = cfg["v_head_dim"]
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

        dtype = cfg["dtype"]
        emb_dim = cfg["emb_dim"]
        q_lora_rank = cfg["q_lora_rank"]
        kv_lora_rank = cfg["kv_lora_rank"]

        # Query: down-project to q_lora_rank, normalize, up-project to all heads.
        self.q_a_proj = nn.Linear(emb_dim, q_lora_rank, bias=False, dtype=dtype)
        self.q_a_norm = RMSNorm(q_lora_rank, eps=cfg["rms_norm_eps"])
        self.q_b_proj = nn.Linear(
            q_lora_rank, self.n_heads * self.q_head_dim, bias=False, dtype=dtype
        )

        # Key/Value: down-project to (kv_lora_rank + rope_dim); the rope slice
        # is shared across heads, the compressed latent is up-projected per head.
        self.kv_a_proj = nn.Linear(
            emb_dim, kv_lora_rank + self.qk_rope_head_dim, bias=False, dtype=dtype
        )
        self.kv_a_norm = RMSNorm(kv_lora_rank, eps=cfg["rms_norm_eps"])
        self.kv_b_proj = nn.Linear(
            kv_lora_rank, self.n_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False, dtype=dtype,
        )

        self.out_proj = nn.Linear(self.n_heads * self.v_head_dim, emb_dim, bias=False, dtype=dtype)
        self.kv_lora_rank = kv_lora_rank

    def forward(self, x, mask, cos, sin):
        b, num_tokens, _ = x.shape

        q = self.q_b_proj(self.q_a_norm(self.q_a_proj(x)))
        q = q.view(b, num_tokens, self.n_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_rope = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        kv_raw = self.kv_a_proj(x)
        compressed_kv, k_rope = torch.split(
            kv_raw, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        compressed_kv = self.kv_a_norm(compressed_kv)
        kv = self.kv_b_proj(compressed_kv)
        kv = kv.view(b, num_tokens, self.n_heads, self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2)
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        # k_rope is shared across heads (no per-head up-projection).
        k_rope = k_rope.view(b, num_tokens, 1, self.qk_rope_head_dim).transpose(1, 2)

        q_rope = apply_rope(q_rope, cos, sin)
        k_rope = apply_rope(k_rope, cos, sin)
        k_rope = k_rope.expand(-1, self.n_heads, -1, -1)

        queries = torch.cat([q_nope, q_rope], dim=-1)
        keys = torch.cat([k_nope, k_rope], dim=-1)

        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores = attn_scores.masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.q_head_dim**0.5, dim=-1)

        context = (attn_weights @ v).transpose(1, 2).reshape(b, num_tokens, self.n_heads * self.v_head_dim)
        return self.out_proj(context)


def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, freq_config=None, dtype=torch.float32):
    assert head_dim % 2 == 0, "Embedding dimension must be even"

    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float() / head_dim))

    if freq_config is not None:
        low_freq_wavelen = freq_config["original_context_length"] / freq_config["low_freq_factor"]
        high_freq_wavelen = freq_config["original_context_length"] / freq_config["high_freq_factor"]

        wavelen = 2 * torch.pi / inv_freq

        inv_freq_scaled = torch.where(
            wavelen > low_freq_wavelen, inv_freq / freq_config["factor"], inv_freq
        )

        smooth_factor = (freq_config["original_context_length"] / wavelen - freq_config["low_freq_factor"]) / (
            freq_config["high_freq_factor"] - freq_config["low_freq_factor"]
        )
        smoothed_inv_freq = (
            (1 - smooth_factor) * (inv_freq / freq_config["factor"]) + smooth_factor * inv_freq
        )

        is_medium_freq = (wavelen <= low_freq_wavelen) & (wavelen >= high_freq_wavelen)
        inv_freq_scaled = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_scaled)
        inv_freq = inv_freq_scaled

    positions = torch.arange(context_length, dtype=dtype)
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)  # (context_length, head_dim // 2)
    angles = torch.cat([angles, angles], dim=1)  # (context_length, head_dim)

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin


def apply_rope(x, cos, sin):
    # x: (batch_size, num_heads, seq_len, head_dim)
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"

    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2:]

    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)

    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)

    return x_rotated.to(dtype=x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5, bias=False):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim)) if bias else None

    def forward(self, x):
        input_dtype = x.dtype
        x = x.to(torch.float32)

        variance = x.pow(2).mean(dim=-1, keepdim=True)
        norm_x = x * torch.rsqrt(variance + self.eps)
        norm_x = norm_x * self.scale

        if self.shift is not None:
            norm_x = norm_x + self.shift

        return norm_x.to(input_dtype)
