"""Scam-or-safe bench for pretrained Zorp checkpoints on the BharatScamBench holdout.

    python -m scamlens.pretrain.probe CKPT [CKPT ...] --version bsb-v2 --name pt-20m-vs-40m

Two scores per checkpoint, both on the same 4,352 validation (holdout) messages:

  probe      the checkpoint is frozen; Zorp's mlx_features.py turns each message
             into its mean and closing-token vectors, and a logistic regression is
             fitted on the train split only (C chosen by 5-fold CV on train). This
             asks what pretraining put into the representation, with no fine-tuning.
  zero-shot  no training of the model: its bits per character on the message is
             the scam score (Zorp's mlx_eval.py --per-doc). One number is fitted, the
             cut-off, chosen on the train split for the best macro-F1 and then applied
             unchanged to the holdout, so accuracy, F1 and recall are honest.
  length     the same one-cut-off rule on message length alone, with no model, as
             the floor a zero-shot score has to beat.

Reported for each: ROC-AUC, recall at 1% and 2% false alarms, the 0.5-threshold
report and every standard slice. This is a bench of pretraining, not a release
candidate: the probe trains on all train sources, including ones Track B's
released weights cannot use (task A4).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from scamlens.eval.data import load, standard_slices, write_report
from scamlens.eval.metrics import sliced_report
from scamlens.eval.rescore import recall_at_fpr
from scamlens.paths import configured_root, reports_dir
from scamlens.pretrain.zorp_run import ZORP_PY, ZORP_TRAIN
from scamlens.runlog import RunLog

TOKENIZER = (configured_root() / "pretrain/tokenizer-v0")


def _jsonl(path: Path, texts: list[str]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")


def _run(cmd: list[str], log: RunLog) -> str:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    log.watch(proc.pid)
    out, _ = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"{Path(cmd[1]).name} failed")
    return out


def _scores(p: np.ndarray, y: np.ndarray, slices: dict) -> dict:
    from sklearn.metrics import roc_auc_score
    return {"roc_auc": round(float(roc_auc_score(y, p)), 4),
            "recall_at_1pct_fpr": round(recall_at_fpr(p, y, 0.01), 4),
            "recall_at_2pct_fpr": round(recall_at_fpr(p, y, 0.02), 4),
            "slices": sliced_report(p, y, slices)}


def probe(train_x, train_y, val_x) -> tuple[np.ndarray, dict]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    search = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                          {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]}, cv=5, scoring="roc_auc", n_jobs=-1)
    search.fit(train_x, train_y)
    return search.predict_proba(val_x)[:, 1], {"C": search.best_params_["logisticregression__C"],
                                                 "cv_roc_auc": round(float(search.best_score_), 4)}


def one_cutoff(train_s: np.ndarray, train_y: np.ndarray, val_s: np.ndarray) -> tuple[np.ndarray, dict]:
    """Probability-like scores from one scalar, with 0.5 at the train-chosen cut-off."""
    from sklearn.metrics import f1_score, roc_auc_score
    sign = 1.0 if roc_auc_score(train_y, train_s) >= 0.5 else -1.0
    tr, va = sign * train_s, sign * val_s
    cuts = np.quantile(tr, np.linspace(0.01, 0.99, 197))
    best = max(cuts, key=lambda c: f1_score(train_y, (tr >= c).astype(int), average="macro"))
    scale = tr.std() or 1.0
    return 1 / (1 + np.exp(-(va - best) / scale)), {"direction": "higher = scam" if sign > 0 else "lower = scam",
                                                     "cutoff": round(float(sign * best), 4)}


def _bpc(path: Path) -> np.ndarray:
    rows = [json.loads(line) for line in path.open()]
    return np.array([r["nats"] / math.log(2) / max(r["chars"], 1) for r in rows])


def bench(checkpoints: list[Path], version: str, name: str) -> dict:
    train, val = load(version)
    slices = standard_slices(train, val)
    results = {}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _jsonl(d / "train.jsonl", train.texts)
        _jsonl(d / "val.jsonl", val.texts)
        for ckpt in checkpoints:
            key = f"{ckpt.parent.name}/{ckpt.name}"
            config = {"checkpoint": str(ckpt), "version": version, "tokenizer_dir": str(TOKENIZER)}
            with RunLog("bench-zorp-probe", f"{name}/{key}", config=config, dataset=version) as log:
                timing = {}
                feats = {}
                for split in ("train", "val"):
                    log.mark(f"features-{split}")
                    t = time.time()
                    out = _run([str(ZORP_PY), str(ZORP_TRAIN / "mlx_features.py"), "--checkpoint", str(ckpt),
                                "--tokenizer-dir", str(TOKENIZER), "--data", str(d / f"{split}.jsonl"),
                                "--out", str(d / f"{split}.npy")], log)
                    timing[f"features_{split}_seconds"] = round(time.time() - t, 1)
                    feats[split] = json.loads(out.strip().splitlines()[-1])
                log.mark("probe")
                t = time.time()
                p, fit = probe(np.load(d / "train.npy"), train.y, np.load(d / "val.npy"))
                timing["probe_fit_seconds"] = round(time.time() - t, 1)

                log.mark("zero-shot")
                for split in ("train", "val"):
                    _run([str(ZORP_PY), str(ZORP_TRAIN / "mlx_eval.py"), "--checkpoint", str(ckpt),
                          "--tokenizer-dir", str(TOKENIZER), "--data", str(d / f"{split}.jsonl"),
                          "--out", str(d / "lm.json"), "--per-doc", str(d / f"perdoc-{split}.jsonl")], log)
                zp, cut = one_cutoff(_bpc(d / "perdoc-train.jsonl"), train.y, _bpc(d / "perdoc-val.jsonl"))
                zero = _scores(zp, val.y, slices) | cut

                results[key] = {"probe": _scores(p, val.y, slices) | fit, "zero_shot": zero,
                                "features": feats, **timing}
                log.set(probe_roc_auc=results[key]["probe"]["roc_auc"],
                        probe_recall_at_1pct_fpr=results[key]["probe"]["recall_at_1pct_fpr"],
                        zero_shot_roc_auc=zero["roc_auc"], **timing)
    lp, lcut = one_cutoff(np.array([len(t) for t in train.texts], float), train.y,
                          np.array([len(t) for t in val.texts], float))
    results["length only (no model)"] = {"zero_shot": _scores(lp, val.y, slices) | lcut}
    report = {"version": version, "n_train": len(train.records), "n_val": len(val.records), "results": results}
    write_report(reports_dir() / f"probe-{name}-{version}.json", report)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoints", type=Path, nargs="+")
    ap.add_argument("--version", default="bsb-v2")
    ap.add_argument("--name", default="zorp")
    args = ap.parse_args(argv)
    report = bench(args.checkpoints, args.version, args.name)
    print(f"{'model':28s} {'method':9s} {'acc':>6s} {'macroF1':>8s} {'F1scam':>7s} {'recall':>7s} "
          f"{'prec':>6s} {'FPR':>6s} {'AUC':>6s} {'R@1%':>6s}")
    for key, r in report["results"].items():
        for method in ("zero_shot", "probe"):
            if method not in r:
                continue
            o = r[method]["slices"]["overall"]
            print(f"{key:28s} {method:9s} {o['accuracy']:6.3f} {o['macro_f1']:8.3f} {o['f1_scam']:7.3f} "
                  f"{o['recall_scam']:7.3f} {o['precision_scam']:6.3f} {o['fpr_legit']:6.3f} {o['roc_auc']:6.3f} "
                  f"{r[method]['recall_at_1pct_fpr']:6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
