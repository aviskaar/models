"""Tiny random model: the ONNX graph matches torch, at other batch and sequence sizes, and padding is inert."""

import numpy as np
import torch

from zorp_arch.export import export_onnx, parity
from zorp_arch.qwen import Decider

RECIPE = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2, rope_theta=10000.0,
              position_encoding="rope", qk_norm=True, rms_norm_eps=1e-6)


def _model():
    torch.manual_seed(0)
    return Decider(RECIPE, 2).eval()


def test_onnx_matches_torch_at_unseen_shapes(tmp_path):
    m, p = _model(), str(tmp_path / "m.onnx")
    export_onnx(m, p)
    rng = np.random.default_rng(0)
    for b, l in [(1, 5), (3, 16), (4, 33)]:  # none equal the export-time shape (2, 16)
        ids = rng.integers(1, 64, (b, l))
        lengths = rng.integers(1, l + 1, b)
        assert parity(m, p, ids, lengths) < 1e-4


def test_padding_does_not_change_logits():
    m = _model()
    ids = torch.randint(1, 64, (1, 7))
    padded = torch.cat([ids, torch.zeros(1, 9, dtype=torch.long)], 1)
    n = torch.tensor([7])
    with torch.no_grad():
        assert torch.allclose(m(ids, n), m(padded, n), atol=1e-5)


def test_fp16_stays_close_and_finite(tmp_path):
    m, p = _model(), str(tmp_path / "m16.onnx")
    export_onnx(m, p, fp16=True)
    ids = np.random.default_rng(1).integers(1, 64, (3, 12))
    d = parity(m, p, ids, np.array([12, 7, 3]))
    assert d < 1e-2  # also false for NaN
