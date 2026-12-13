"""Re-score saved checkpoints on a dataset version, without retraining.

    python -m scamlens.eval.rescore --version bsb-v2 CHECKPOINT_DIR [...]

Used when a dataset's labels or language tags change but its messages do not
(v1 -> v2 corrected language tags only). Saves P(scam) per validation row next
to the checkpoint and writes a report with every slice, ROC-AUC, and recall at
a fixed false-alarm rate, so models can be compared independently of where
their 0.5 threshold happens to fall.

S1-A checkpoints are Hugging Face directories; NDM checkpoints are a model.pt
state dict, asked the verdict question in its first training wording.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from scamlens.paths import data_root

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HOME", str(data_root() / "hf-cache"))

from scamlens.eval.data import load, standard_slices, write_report  # noqa: E402
from scamlens.eval.metrics import sliced_report  # noqa: E402
from scamlens.paths import reports_dir  # noqa: E402
from scamlens.runlog import RunLog  # noqa: E402


def recall_at_fpr(p: np.ndarray, y: np.ndarray, fpr: float) -> float:
    """Recall on scams at the threshold that flags `fpr` of legitimate messages."""
    thr = np.quantile(p[y == 0], 1 - fpr)
    return float((p[y == 1] > thr).mean())


def predict(ckpt: Path, texts: list[str], records: list[dict], dev) -> np.ndarray:
    if (ckpt / "model.pt").exists():
        from scamlens.ndm.model import NDM
        from scamlens.ndm.serialize import Question
        from scamlens.ndm.train import MODEL_ID, VERDICT, answer

        model = NDM.from_pretrained(MODEL_ID)
        model.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu"))
        model.to(dev)
        text, opts = VERDICT["train"][0]
        ans = answer(model, records, lambda r: [Question("choice", text, opts)])
        return np.array([a[0].exp()[0].item() for a in ans])
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scamlens.baselines.mmbert import predict as s1a_predict

    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(dev)
    return s1a_predict(model, tok, texts, dev, max_len=160)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default="bsb-v2")
    ap.add_argument("checkpoints", nargs="+", type=Path)
    args = ap.parse_args(argv)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train, val = load(args.version)
    slices = standard_slices(train, val)
    with RunLog("eval-rescore", f"rescore-{args.version}-{len(args.checkpoints)}ckpt", config=vars(args),
                dataset=args.version) as log:
        for ckpt in args.checkpoints:
            log.mark(f"score:{ckpt.name}")
            p = predict(ckpt, val.texts, val.records, dev)
            np.save(ckpt / f"val_p_scam_{args.version}.npy", p)
            report = sliced_report(p, val.y, slices)
            report["overall"]["recall_at_fpr_2pct"] = recall_at_fpr(p, val.y, 0.02)
            report["overall"]["recall_at_fpr_1pct"] = recall_at_fpr(p, val.y, 0.01)
            report["checkpoint"] = str(ckpt)
            report["run"] = log.ref()
            write_report(reports_dir() / f"rescore-{args.version}-{ckpt.name}.json", report)
            o = report["overall"]
            print(json.dumps({"ckpt": ckpt.name, "auc": round(o["roc_auc"], 4), "f1": round(o["macro_f1"], 4),
                              "recall@2%": round(o["recall_at_fpr_2pct"], 4)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
