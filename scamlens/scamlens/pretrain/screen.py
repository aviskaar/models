"""Score fine-tune runs on their calibration split only (for choosing settings without the holdout).

    python -m scamlens.pretrain.screen NAME/MODEL [...] [--ensemble]

Per run: log loss, ROC-AUC, recall at 0.5% / 1% false alarms, and accuracy and false alarms at 0.5,
all on the calibration messages held back from train. --ensemble also scores the mean of the runs'
probabilities (they must share one calibration split, i.e. one --calib-fraction).

With --match VERSION, every calibration message is weighted by how common its
(source, label) is in that version's holdout relative to the calibration split,
so the weighted false-alarm rate reflects the holdout's mix of easy and hard
legitimate messages. Only the holdout's composition is read, never a prediction
on it. --target-fpr then picks the threshold on the weighted calibration split
that gives that false-alarm rate, and reports accuracy and recall there.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from scamlens.eval.rescore import recall_at_fpr
from scamlens.paths import data_root


def load_calib(spec: str):
    name, model = spec.split("/")
    work = data_root() / "runs" / f"zorp-decide-{name}"
    ids = [json.loads(line)["text"] for line in (work / "calib.jsonl").open()]
    y = np.array([json.loads(line)["label"] == "scam" for line in (work / "calib.jsonl").open()], int)
    p = np.array([json.loads(line)["scam"] for line in (work / model / "calib_predictions.jsonl").open()])
    return ids, y, p


def match_weights(version: str, fraction: float = 0.1, cal: list[dict] | None = None) -> np.ndarray:
    """Per-message weights for `cal` (default: the --calib-fraction split) matching the holdout's mix."""
    from collections import Counter
    from scamlens.data.importers import origin
    from scamlens.eval.data import load
    from scamlens.pretrain.decide import calib_split
    train, val = load(version)
    if cal is None:
        _, cal = calib_split(train.records, fraction)
    key = lambda r: (origin(r), r["label"])
    hc, cc = Counter(map(key, val.records)), Counter(map(key, cal))
    return np.array([(hc[key(r)] / len(val.records)) / (cc[key(r)] / len(cal)) for r in cal])


def at_target(y, p, w, target: float) -> dict:
    """Threshold where the weighted legitimate share flagged first drops to `target`."""
    legit = y == 0
    order = np.sort(np.unique(p))
    wl = w[legit].sum()
    best = None
    for t in order:
        if (w[legit & (p >= t)].sum() / wl) <= target:
            best = t
            break
    pr = p >= best
    acc = float((w * (pr == y)).sum() / w.sum())
    return {"threshold": round(float(best), 5), "w_fpr": round(float(w[legit & pr].sum() / wl), 4),
            "w_recall": round(float(w[(y == 1) & pr].sum() / w[y == 1].sum()), 4), "w_acc": round(acc, 4)}


def score(y, p) -> dict:
    q = np.clip(p, 1e-6, 1 - 1e-6)
    pr = p >= 0.5
    return {"n": int(len(y)), "logloss": round(float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))), 4),
            "auc": round(float(roc_auc_score(y, p)), 5), "r_at_0.5pct": round(recall_at_fpr(p, y, 0.005), 4),
            "r_at_1pct": round(recall_at_fpr(p, y, 0.01), 4), "acc": round(float((pr == y).mean()), 4),
            "fpr": round(float(pr[y == 0].mean()), 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ensemble", action="store_true")
    ap.add_argument("--match", help="weight the calibration split to this version's holdout mix")
    ap.add_argument("--target-fpr", type=float, default=0.0125)
    args = ap.parse_args(argv)
    ps, base = [], None
    w = match_weights(args.match) if args.match else None
    for spec in args.runs:
        texts, y, p = load_calib(spec)
        if base is None:
            base = (texts, y)
        extra = at_target(y, p, w, args.target_fpr) if w is not None else {}
        print(f"{spec:44s} {score(y, p)} {extra}")
        if texts == base[0]:
            ps.append(p)
    if args.ensemble and len(ps) > 1:
        pe = np.mean(ps, axis=0)
        extra = at_target(base[1], pe, w, args.target_fpr) if w is not None else {}
        print(f"{'ensemble of ' + str(len(ps)):44s} {score(base[1], pe)} {extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
