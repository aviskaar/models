"""The Tier 1 gate refuses drift, and the manifest it writes carries real hashes."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from zorp_arch import package
from zorp_arch.qwen import Decider
from zorp_arch.tests.test_export import RECIPE


def _fixture(tmp_path):
    torch.manual_seed(0)
    d = tmp_path / "m"
    d.mkdir()
    from safetensors.torch import save_file

    save_file(Decider(RECIPE, 2).state_dict(), str(d / "model.safetensors"))
    (d / "decide.json").write_text(json.dumps({"recipe": {**RECIPE, "max_position_embeddings": 32}, "options": ["safe", "scam"]}))
    vocab = {"<|endoftext|>": 0, "[UNK]": 1, **{w: i + 2 for i, w in enumerate("hello world click here now".split())}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "tok.json"))
    (tmp_path / "golden.json").write_text(json.dumps({"messages": ["hello world", "click here now", "world"]}))
    return SimpleNamespace(model_dir=str(d), tokenizer=str(tmp_path / "tok.json"), golden=str(tmp_path / "golden.json"),
                           out=str(tmp_path / "out"), id="tiny-model", version="1.0.0", capability="Tiny",
                           url=["https://m.example.invalid/tiny", "https://hf.example.invalid/tiny"],
                           latency_ms=5000, memory_mb=100, tolerance=0.01, opset=17,
                           prefix="<|endoftext|>", suffix="<|endoftext|>")


def test_manifest_has_real_hashes_and_mirror_first_urls(tmp_path):
    a = _fixture(tmp_path)
    m = package.build(a)
    onnx = (tmp_path / "out" / "model.onnx").read_bytes()
    assert m["model"]["artifact"]["sha256"] == hashlib.sha256(onnx).hexdigest()
    assert m["model"]["artifact"]["size_bytes"] == len(onnx)
    assert m["model"]["artifact"]["urls"][0].startswith("https://m.example")
    assert m["parity"]["golden_set_sha256"] == hashlib.sha256((tmp_path / "golden.json").read_bytes()).hexdigest()
    assert "signature" not in m


def test_gate_refuses_when_drift_exceeds_tolerance(tmp_path):
    a = _fixture(tmp_path)
    a.tolerance = 1e-12  # fp16 cannot meet this
    with pytest.raises(SystemExit, match="parity"):
        package.build(a)
    assert not (tmp_path / "out" / "manifest.json").exists()
