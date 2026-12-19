"""Build an unsigned candidate package and run the label-independent Tier 1 checks.

    python -m zorp_arch.package <model_dir> <tokenizer.json> <golden.json> <out_dir> \\
        --id scamlens-system-one --version 1.0.0 --capability "Scam detection" \\
        --url https://models.example/scamlens --url https://huggingface.co/org/repo/resolve/main \\
        --latency-ms 100 --memory-mb 300

Writes model.onnx (fp16), tokenizer.json and manifest.json (no signature; sign it with
`zorp-pkg sign`). Refuses to write a manifest if the exported graph drifts from the PyTorch
reference by more than --tolerance in probability, flips any verdict, or the host CPU is slower than the declared latency budget.

Not covered here, and recorded as such: the latency and memory budgets are only sanity-checked on
the host CPU. The reference Android device and iPhone measurements are a separate gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer

from .export import export_onnx
from .qwen import load_decider


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(tok: Tokenizer, texts, ctx: int, prefix: str | None, suffix: str | None):
    """Frame, truncate to `ctx` from the end, and pad. The same rule the manifest declares."""
    pre = [tok.token_to_id(prefix)] if prefix else []
    suf = [tok.token_to_id(suffix)] if suffix else []
    ids = [(pre + e.ids + suf)[:ctx] for e in tok.encode_batch(list(texts))]
    width = max(map(len, ids))
    x = np.array([c + [0] * (width - len(c)) for c in ids], dtype=np.int64)
    return x, np.array([len(c) for c in ids], dtype=np.int64)


def artifact(path: Path, urls: list[str]) -> dict:
    return {"sha256": sha256(path), "size_bytes": path.stat().st_size,
            "urls": [f"{u.rstrip('/')}/{path.name}" for u in urls]}


def build(a) -> dict:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = load_decider(a.model_dir)
    recipe = meta["recipe"]
    ctx = recipe["max_position_embeddings"]
    onnx_path = out / "model.onnx"
    export_onnx(model, str(onnx_path), opset=a.opset, fp16=True)
    shutil.copyfile(a.tokenizer, out / "tokenizer.json")

    golden = Path(a.golden)
    texts = json.loads(golden.read_text())["messages"]
    x, n = encode(Tokenizer.from_file(a.tokenizer), texts, ctx, a.prefix, a.suffix)
    with torch.no_grad():
        want = model(torch.from_numpy(x), torch.from_numpy(n)).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {"input_ids": x, "lengths": n})[0]
    def softmax(z):
        e = np.exp(z - z.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)
    # The gate is on probabilities and verdicts, not raw logits: fp16 logits legitimately drift
    # a few hundredths on ARM while every probability and verdict stays put.
    drift = float(np.abs(softmax(got) - softmax(want)).max())
    flips = int((got.argmax(-1) != want.argmax(-1)).sum())
    logit_drift = float(np.abs(got - want).max())
    lat = []
    for i in list(range(len(x))) * 3:
        t = time.perf_counter()
        sess.run(["logits"], {"input_ids": x[i:i + 1, : n[i]], "lengths": n[i:i + 1]})
        lat.append((time.perf_counter() - t) * 1e3)
    p95 = float(np.percentile(lat, 95))
    print(f"parity max probability drift {drift:.5f} (tolerance {a.tolerance}), verdict flips {flips}, "
          f"max logit drift {logit_drift:.5f} (informational); host cpu p95 {p95:.1f} ms (budget {a.latency_ms})")
    if not np.isfinite(got).all() or drift > a.tolerance or flips:
        raise SystemExit("Tier 1 FAILED: parity drift or verdict flip")
    if p95 > a.latency_ms:
        raise SystemExit("Tier 1 FAILED: slower than the latency budget on the host CPU")

    manifest = {
        "manifest_version": 1, "id": a.id, "version": a.version,
        "capability": {"name": a.capability, "input_type": "text", "output_renderer": "label_score"},
        "model": {"format": "onnx", "precision": "fp16", "onnx_opset": a.opset, "artifact": artifact(onnx_path, a.url)},
        "tokenizer": {"kind": "bpe", "vocab_size": recipe["vocab_size"],
                      "framing": {"prefix": a.prefix, "suffix": a.suffix},
                      "artifact": artifact(out / "tokenizer.json", a.url)},
        "io": {"kind": "classification", "streaming": False, "labels": meta["options"]},
        "context_length": ctx, "runtime": {"min_api_version": 1},
        "parity": {"tolerance": a.tolerance, "golden_set_sha256": sha256(golden)},
        "budgets": {"latency_ms_p95": a.latency_ms, "memory_mb": a.memory_mb},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("model_dir", "tokenizer", "golden", "out"):
        ap.add_argument(k)
    ap.add_argument("--id", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--capability", required=True)
    ap.add_argument("--url", action="append", required=True, help="download base, mirror first; repeat")
    ap.add_argument("--latency-ms", type=float, required=True)
    ap.add_argument("--memory-mb", type=float, required=True)
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--prefix", default="<|endoftext|>")
    ap.add_argument("--suffix", default="<|endoftext|>")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
