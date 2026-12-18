"""Export a Decider to ONNX and measure parity of the exported graph against torch.

    python -m zorp_arch.export <model_dir> <out.onnx> [--fp16]
"""

from __future__ import annotations

import argparse

import numpy as np
import torch


def export_onnx(model, path: str, opset: int = 17, fp16: bool = False) -> None:
    ids = torch.zeros(2, 16, dtype=torch.long)
    lengths = torch.tensor([16, 9], dtype=torch.long)
    torch.onnx.export(
        model, (ids, lengths), path, opset_version=opset, dynamo=False,
        input_names=["input_ids", "lengths"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "lengths": {0: "batch"}, "logits": {0: "batch"}},
    )
    if fp16:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16

        m = convert_float_to_float16(onnx.load(path), keep_io_types=True)
        onnx.save(m, path)


def parity(model, path: str, ids: np.ndarray, lengths: np.ndarray) -> float:
    """Max abs logit difference between torch and the ONNX graph on one batch."""
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {"input_ids": ids.astype(np.int64), "lengths": lengths.astype(np.int64)})[0]
    with torch.no_grad():
        want = model(torch.from_numpy(ids).long(), torch.from_numpy(lengths).long()).numpy()
    return float(np.abs(got - want).max())


if __name__ == "__main__":
    from .qwen import load_decider

    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--fp16", action="store_true")
    a = ap.parse_args()
    export_onnx(load_decider(a.model_dir)[0], a.out, fp16=a.fp16)
