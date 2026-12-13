"""Floor baseline: character + word n-grams, logistic regression (architecture review, E3).

    python -m scamlens.baselines.ngram

A ~1 MB model with sub-millisecond latency. If it clears the gates, the
selection rule says it ships; if not, it shows how much the neural models add.
Only the verdict (scam vs legitimate) is trained: it is a plain classifier,
not a decision model.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from scamlens.eval.data import load, standard_slices, write_report
from scamlens.eval.metrics import latency_ms, sliced_report
from scamlens.runlog import RunLog
from scamlens.paths import checkpoints_dir, reports_dir


def make_model(c: float = 4.0) -> Pipeline:
    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                                 max_features=200_000)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 token_pattern=r"<\w+>|\b\w+\b", max_features=100_000)),
    ])
    return Pipeline([("feats", feats),
                     ("clf", LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default="bsb-v0")
    ap.add_argument("--c", type=float, default=4.0)
    args = ap.parse_args(argv)
    with RunLog('baseline-ngram', f"ngram-{args.version}", config=vars(args), dataset=args.version, seed=None) as log:
        return _main(args, log)


def _main(args, log):
    log.mark("train")
    train, val = load(args.version)
    model = make_model(args.c)
    start = time.perf_counter()
    model.fit(train.texts, train.y)
    train_s = time.perf_counter() - start

    log.mark("eval")
    p = model.predict_proba(val.texts)[:, 1]
    report = sliced_report(p, val.y, standard_slices(train, val))
    blob = pickle.dumps(model)
    report["model"] = {
        "name": "ngram-logreg", "dataset": args.version, "C": args.c, "train_seconds": round(train_s, 1),
        "size_mb": round(len(blob) / 1e6, 2),
        "nonzero_weights": int(np.count_nonzero(model.named_steps["clf"].coef_)),
        "latency": latency_ms(lambda t: model.predict_proba([t]), val.texts[:300]),
    }

    log.set(train_rows=len(train.texts), val_rows=len(val.texts), size_mb=report["model"]["size_mb"])
    report["run"] = log.ref()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    write_report(reports_dir() / f"ngram-{args.version}-{stamp}.json", report)
    (checkpoints_dir() / f"ngram-{args.version}.pkl").write_bytes(blob)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
