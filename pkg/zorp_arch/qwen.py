"""PyTorch reference for the Qwen-style decoder and mean-pool classifier head.

This is the exportable source of truth (ADR 0154 in aviskaar/zorp). Training stays
in MLX; this file mirrors `scamlens_mlx.py` module for module, so MLX safetensors
load here unchanged and the parameter names are identical.
"""

from __future__ import annotations

import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9  # additive mask value, same as the MLX path


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dims))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope(x, theta: float):
    """Rotate-half RoPE over [B, L, H, D], positions 0..L-1."""
    L, half = x.shape[1], x.shape[-1] // 2
    inv_freq = 1.0 / (theta ** (torch.arange(half, dtype=torch.float32) / half))
    ang = torch.arange(L, dtype=torch.float32)[:, None] * inv_freq  # [L, half]
    cos, sin = ang.cos()[None, :, None, :], ang.sin()[None, :, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class QwenAttention(nn.Module):
    def __init__(self, d, h_q, h_kv, qk_norm=True, eps=1e-6, rope_theta=None):
        super().__init__()
        self.rope_theta, self.h_q, self.h_kv = rope_theta, h_q, h_kv
        self.head_dim = d // h_q
        self.wq = nn.Linear(d, h_q * self.head_dim, bias=False)
        self.wk = nn.Linear(d, h_kv * self.head_dim, bias=False)
        self.wv = nn.Linear(d, h_kv * self.head_dim, bias=False)
        self.wo = nn.Linear(h_q * self.head_dim, d, bias=False)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps)
            self.k_norm = RMSNorm(self.head_dim, eps)

    def forward(self, x, mask):
        B, L, _ = x.shape
        q = self.wq(x).reshape(B, L, self.h_q, self.head_dim)
        k = self.wk(x).reshape(B, L, self.h_kv, self.head_dim)
        v = self.wv(x).reshape(B, L, self.h_kv, self.head_dim)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rope_theta is not None:
            q, k = rope(q, self.rope_theta), rope(k, self.rope_theta)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, H, L, D]
        rep = self.h_q // self.h_kv
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim) + mask
        out = F.softmax(att, dim=-1) @ v
        return self.wo(out.transpose(1, 2).reshape(B, L, -1))


class SwiGLU(nn.Module):
    def __init__(self, d, d_ffn):
        super().__init__()
        self.gate = nn.Linear(d, d_ffn, bias=False)
        self.up = nn.Linear(d, d_ffn, bias=False)
        self.down = nn.Linear(d_ffn, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, d, h_q, h_kv, d_ffn, qk_norm=True, eps=1e-6, rope_theta=None):
        super().__init__()
        self.attn_norm = RMSNorm(d, eps)
        self.attn = QwenAttention(d, h_q, h_kv, qk_norm, eps, rope_theta)
        self.ffn_norm = RMSNorm(d, eps)
        self.ffn = SwiGLU(d, d_ffn)

    def forward(self, x, mask):
        x = x + self.attn(self.attn_norm(x), mask)
        return x + self.ffn(self.ffn_norm(x))


class QwenModel(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        d, eps = c["hidden_size"], c.get("rms_norm_eps", 1e-6)
        theta = c.get("rope_theta", 10000.0) if c.get("position_encoding") == "rope" else None
        self.embed = nn.Embedding(c["vocab_size"], d)
        self.layers = nn.ModuleList(
            TransformerBlock(d, c["num_attention_heads"], c["num_key_value_heads"],
                             c["intermediate_size"], c.get("qk_norm", True), eps, theta)
            for _ in range(c["num_hidden_layers"])
        )
        self.norm = RMSNorm(d, eps)


class Decider(nn.Module):
    """Backbone plus a linear head over the mean-pooled final hidden state."""

    def __init__(self, recipe: dict, n_options: int, attention: str = "causal"):
        super().__init__()
        self.backbone = QwenModel(recipe)
        self.head = nn.Linear(recipe["hidden_size"], n_options)
        self.attention = attention

    def forward(self, ids, lengths):
        """ids [B, L] int64, lengths [B] int64 -> logits [B, n_options]."""
        L = ids.shape[1]
        keys = torch.arange(L)[None, :] < lengths[:, None]  # [B, L] valid keys
        mask = torch.where(keys[:, None, None, :], 0.0, NEG)
        if self.attention == "causal":
            causal = torch.triu(torch.full((L, L), NEG), diagonal=1)
            mask = mask + causal[None, None]
        h = self.backbone.embed(ids)
        for layer in self.backbone.layers:
            h = layer(h, mask)
        h = self.backbone.norm(h)
        valid = keys.to(h.dtype)[..., None]
        return self.head((h * valid).sum(1) / valid.sum(1))


def load_decider(model_dir: str) -> tuple[Decider, dict]:
    """Load a fine-tuned folder (decide.json + model.safetensors) saved by the MLX trainer."""
    from safetensors.torch import load_file

    with open(f"{model_dir}/decide.json") as f:
        meta = json.load(f)
    model = Decider(meta["recipe"], len(meta["options"]), meta.get("attention", "causal"))
    model.load_state_dict(load_file(f"{model_dir}/model.safetensors"), strict=True)
    return model.eval(), meta
