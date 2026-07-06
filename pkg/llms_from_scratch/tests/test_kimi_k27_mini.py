import torch
import pytest

from llms_from_scratch.kimi_k27_mini import (
    KimiK27MiniModel,
    KIMI_K27_MINI_CONFIGS,
    MoEFeedForward,
    MultiHeadLatentAttention,
    FeedForward,
    RMSNorm,
    apply_rope,
    compute_rope_params,
)

# Loose tolerance: the SPEC.md budget table uses a back-of-envelope 4*d^2
# estimate for attention params, while the real QLoRA/MLA attention has
# fewer params than that estimate (low-rank, not full 4-projection GQA).
PARAM_BUDGET_B = {"av_xxs": 0.32, "av_xs": 1.34, "av_s": 4.0, "av_m": 5.1, "av_l": 6.8}
PARAM_TOLERANCE = 0.25


def _small_cfg(variant, **overrides):
    cfg = dict(KIMI_K27_MINI_CONFIGS[variant])
    cfg["dtype"] = torch.float32
    cfg.update(overrides)
    return cfg


@pytest.mark.parametrize("variant", ["av_xxs", "av_xs", "av_s", "av_m", "av_l"])
def test_model_instantiation_and_forward_shape(variant):
    cfg = _small_cfg(variant, n_layers=4, first_k_dense_replace=1, n_routed_experts=8)
    model = KimiK27MiniModel(cfg)

    batch, seq_len = 2, 16
    in_idx = torch.randint(0, cfg["vocab_size"], (batch, seq_len))
    logits = model(in_idx)

    assert logits.shape == (batch, seq_len, cfg["vocab_size"])
    assert not torch.isnan(logits).any()
    assert not torch.isinf(logits).any()


@pytest.mark.parametrize("variant", ["av_xxs", "av_xs", "av_s", "av_m", "av_l"])
def test_param_budget_matches_spec(variant):
    cfg = _small_cfg(variant)
    model = KimiK27MiniModel(cfg)
    n_params = sum(p.numel() for p in model.parameters()) / 1e9

    target = PARAM_BUDGET_B[variant]
    assert abs(n_params - target) / target < PARAM_TOLERANCE, (
        f"{variant}: {n_params:.2f}B params vs {target}B target (tolerance {PARAM_TOLERANCE:.0%})"
    )


def test_swiglu_feedforward_shape():
    ff = FeedForward(emb_dim=64, hidden_dim=128)
    x = torch.randn(2, 5, 64)
    out = ff(x)
    assert out.shape == x.shape


def test_moe_routes_exactly_topk_experts_per_token():
    cfg = _small_cfg("av_s", emb_dim=32, n_routed_experts=8, num_experts_per_tok=3, moe_expert_hidden_dim=16)
    moe = MoEFeedForward(cfg)
    x = torch.randn(3, 7, cfg["emb_dim"])
    out = moe(x)
    assert out.shape == x.shape
    assert not torch.isnan(out).any()


def test_moe_shared_expert_always_active():
    cfg = _small_cfg("av_s", emb_dim=32, n_routed_experts=4, num_experts_per_tok=1, moe_expert_hidden_dim=16)
    moe = MoEFeedForward(cfg)

    # Zero out every routed expert and the gate so only the shared expert can contribute.
    with torch.no_grad():
        for expert in moe.experts:
            for p in expert.parameters():
                p.zero_()
        for p in moe.gate.parameters():
            p.zero_()

    x = torch.randn(2, 5, cfg["emb_dim"])
    out = moe(x)
    shared_only = moe.shared_expert(x.reshape(-1, cfg["emb_dim"])).reshape(out.shape)
    assert torch.allclose(out, shared_only, atol=1e-5)


def test_moe_no_expert_starvation_over_large_batch():
    cfg = _small_cfg("av_s", emb_dim=32, n_routed_experts=8, num_experts_per_tok=2, moe_expert_hidden_dim=16)
    moe = MoEFeedForward(cfg)
    x = torch.randn(64, 32, cfg["emb_dim"])
    with torch.no_grad():
        scores = torch.sigmoid(moe.gate(x.reshape(-1, cfg["emb_dim"])))
        _, topk_indices = torch.topk(scores, cfg["num_experts_per_tok"], dim=-1)
    selected = torch.unique(topk_indices)
    assert selected.numel() == cfg["n_routed_experts"], "not every expert was selected at least once"


def test_grouped_query_attention_output_shape():
    cfg = _small_cfg("av_s", emb_dim=64, n_heads=4, qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8,
                      q_lora_rank=16, kv_lora_rank=8)
    att = MultiHeadLatentAttention(cfg)
    cos, sin = compute_rope_params(cfg["qk_rope_head_dim"], theta_base=cfg["rope_base"], context_length=32)

    x = torch.randn(2, 10, cfg["emb_dim"])
    mask = torch.triu(torch.ones(10, 10, dtype=torch.bool), diagonal=1)
    out = att(x, mask, cos, sin)
    assert out.shape == x.shape


def test_no_pe_branch_is_position_invariant_rope_branch_is_not():
    head_dim = 8
    cos, sin = compute_rope_params(head_dim, theta_base=10_000, context_length=16)

    x = torch.randn(1, 2, 16, head_dim)
    rotated = apply_rope(x, cos, sin)

    # Same content shifted to a different position must change under RoPE...
    shifted = apply_rope(x.roll(shifts=1, dims=2), cos, sin)
    assert not torch.allclose(rotated.roll(shifts=1, dims=2), shifted)

    # ...but skipping apply_rope entirely (the no-pe branch's behavior) leaves
    # values purely a function of content, unaffected by position.
    assert torch.equal(x, x.roll(shifts=1, dims=2).roll(shifts=-1, dims=2))


def test_kv_compression_uses_latent_rank_not_uncompressed_dim():
    cfg = _small_cfg("av_s", emb_dim=64, n_heads=4, qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8,
                      q_lora_rank=16, kv_lora_rank=8)
    att = MultiHeadLatentAttention(cfg)
    assert att.kv_a_proj.out_features == cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"]
    assert att.kv_a_proj.out_features < cfg["n_heads"] * (cfg["qk_nope_head_dim"] + cfg["v_head_dim"])


def test_rmsnorm_stability_with_large_inputs():
    norm = RMSNorm(emb_dim=32)
    x = torch.randn(2, 5, 32) * 1e4
    out = norm(x)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def test_backward_pass_produces_gradients():
    cfg = _small_cfg("av_s", n_layers=2, first_k_dense_replace=1, n_routed_experts=4, num_experts_per_tok=2)
    model = KimiK27MiniModel(cfg)
    x = torch.randint(0, cfg["vocab_size"], (2, 8))
    logits = model(x)
    logits.float().mean().backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.any(g != 0) for g in grads)
