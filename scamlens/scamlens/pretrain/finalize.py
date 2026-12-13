"""Score one finished Track B candidate on the holdout, with its cut-off fixed beforehand.

    python -m scamlens.pretrain.finalize NAME/MODEL [...] --label round2 --target-fpr 0.0125

The candidate is the mean of the given runs' probabilities (one run is a single model). Its
cut-off is chosen on the calibration split alone, weighted to the holdout's (source, label) mix
(scamlens.pretrain.screen), to give --target-fpr. Only then is the holdout scored, once, at that
cut-off and at 0.5: accuracy, macro F1, recall, false alarms, ROC-AUC and every standard slice.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from scamlens.eval.data import load, standard_slices, write_report
from scamlens.paths import data_root, reports_dir
from scamlens.pretrain.screen import at_target, load_calib, match_weights
from scamlens.runlog import RunLog


def holdout_probs(spec: str) -> np.ndarray:
    name, model = spec.split("/")
    path = data_root() / "runs" / f"zorp-decide-{name}" / model / "predictions.jsonl"
    return np.array([json.loads(line)["scam"] for line in path.open()])


def at(p: np.ndarray, y: np.ndarray, t: float) -> dict:
    pr = (p >= t).astype(int)
    return {"accuracy": round(float((pr == y).mean()), 4), "macro_f1": round(float(f1_score(y, pr, average="macro")), 4),
            "recall": round(float(pr[y == 1].mean()), 4), "false_alarms": round(float(pr[y == 0].mean()), 4),
            "false_alarm_count": int(pr[y == 0].sum()), "missed_scams": int((pr[y == 1] == 0).sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--label", required=True)
    ap.add_argument("--version", default="bsb-v3")
    ap.add_argument("--target-fpr", type=float, default=0.0125)
    ap.add_argument("--oof", action="store_true",
                    help="the runs are cross-fitting folds: choose the cut-off on their out-of-fold scores over "
                         "all of train (weighted to the holdout mix), and score the holdout with their mean")
    args = ap.parse_args(argv)
    train, val = load(args.version)
    y = val.y
    with RunLog("finalize-track-b", args.label, config=vars(args), dataset=args.version) as log:
        if args.oof:
            by_id = {r["id"]: r for r in train.records}
            # Runs that left out the same fold (same calib_ids) are averaged, so each train message's
            # out-of-fold score is an ensemble of the same size as each fold's share of the candidate.
            folds: dict[str, list] = {}
            for spec in args.runs:
                name, _ = spec.split("/")
                fold_ids = (data_root() / "runs" / f"zorp-decide-{name}" / "calib_ids.json").read_text()
                folds.setdefault(fold_ids, []).append(spec)
            sizes = {len(v) for v in folds.values()}
            assert len(sizes) == 1, f"every fold needs the same number of runs, got {sizes}"
            ids, ys, ps = [], [], []
            for fold_ids, specs in folds.items():
                ids += json.loads(fold_ids)
                ys.append(load_calib(specs[0])[1])
                ps.append(np.mean([load_calib(s)[2] for s in specs], axis=0))
            assert len(set(ids)) == len(ids) == len(train.records), "folds must cover train exactly once"
            cal_y, cal_p = np.concatenate(ys), np.concatenate(ps)
            w = match_weights(args.version, cal=[by_id[i] for i in ids])
        else:
            cal_y = load_calib(args.runs[0])[1]
            cal_p = np.mean([load_calib(s)[2] for s in args.runs], axis=0)
            w = match_weights(args.version)
        chosen = at_target(cal_y, cal_p, w, args.target_fpr)
        t = chosen["threshold"]
        p = np.mean([holdout_probs(s) for s in args.runs], axis=0)
        slices = {}
        for name, m in standard_slices(train, val).items():
            if m.sum() >= 30:
                pr = p[m] >= t
                slices[name] = {"n": int(m.sum()),
                                "false_alarms": round(float(pr[y[m] == 0].mean()), 4) if (y[m] == 0).any() else None,
                                "recall": round(float(pr[y[m] == 1].mean()), 4) if (y[m] == 1).any() else None}
        report = {"runs": args.runs, "models": len(args.runs), "calibration_choice": chosen,
                  "holdout_at_cutoff": at(p, y, t), "holdout_at_0.5": at(p, y, 0.5),
                  "holdout_roc_auc": round(float(roc_auc_score(y, p)), 5), "slices_at_cutoff": slices}
        log.set(cutoff=t, holdout_at_cutoff=report["holdout_at_cutoff"], holdout_roc_auc=report["holdout_roc_auc"])
    write_report(reports_dir() / f"finalize-{args.label}-{args.version}.json", report)
    print(json.dumps({k: report[k] for k in ("models", "calibration_choice", "holdout_at_cutoff", "holdout_at_0.5",
                                             "holdout_roc_auc")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
