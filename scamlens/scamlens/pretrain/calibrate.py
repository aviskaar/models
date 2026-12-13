"""Calibrate Zorp decision fine-tunes and set an "unsure" band, from a calibration split.

    python -m scamlens.pretrain.calibrate --runs ft-cal-s0/40m-causal ft-cal-s1/40m-causal --version bsb-v3

For each run (made by scamlens.pretrain.decide --calib-fraction):
1. Temperature scaling: one number T, fitted on the calibration split by
   likelihood, so P(scam) = sigmoid(logit / T). It changes confidence, never
   the ranking or the answer at 0.5.
2. An "unsure" band, also chosen on the calibration split only: above HI is
   "scam", chosen so at most --max-fpr of legitimate calibration messages land
   there; below LO is "safe", chosen so at most --max-miss of calibration scams
   land there; between the two the model says "unsure" instead of guessing.
3. The holdout is then scored with T, LO and HI fixed: calibration error before
   and after, and with the band, how many messages get an answer and how good
   those answers are, overall and per language.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from scamlens.eval.data import load, standard_slices, write_report
from scamlens.eval.metrics import ece
from scamlens.paths import data_root, reports_dir
from scamlens.runlog import RunLog


def logits(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    def nll(t):
        q = np.clip(1 / (1 + np.exp(-z / t)), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    lo, hi = math.log(0.05), math.log(20.0)
    for _ in range(80):  # golden-section search on log T
        a, b = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if nll(math.exp(a)) < nll(math.exp(b)):
            hi = b
        else:
            lo = a
    return float(math.exp((lo + hi) / 2))


def band(p: np.ndarray, y: np.ndarray, max_fpr: float, max_miss: float) -> tuple[float, float]:
    """LO and HI from calibration probabilities; LO <= HI always."""
    legit, scam = np.sort(p[y == 0]), np.sort(p[y == 1])
    hi = float(legit[min(len(legit) - 1, int(math.ceil(len(legit) * (1 - max_fpr))))]) + 1e-9
    lo = float(scam[int(math.floor(len(scam) * max_miss))])
    if lo > hi:
        lo = hi = (lo + hi) / 2
    return max(lo, 0.0), min(hi, 1.0)


def with_band(p, y, lo, hi) -> dict:
    scam_call, safe_call = p >= hi, p < lo
    unsure = ~(scam_call | safe_call)
    answered = ~unsure
    legit, scam = y == 0, y == 1
    acc = float(((scam_call & scam) | (safe_call & legit))[answered].mean()) if answered.any() else None
    return {"n": int(len(y)), "unsure_rate": round(float(unsure.mean()), 4),
            "answered_accuracy": round(acc, 4) if acc is not None else None,
            "false_alarms": round(float(scam_call[legit].mean()), 4) if legit.any() else None,
            "scams_called_scam": round(float(scam_call[scam].mean()), 4) if scam.any() else None,
            "scams_called_safe": round(float(safe_call[scam].mean()), 4) if scam.any() else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="NAME/MODEL, e.g. ft-cal-s0/40m-causal")
    ap.add_argument("--version", default="bsb-v3")
    ap.add_argument("--max-fpr", type=float, default=0.01)
    ap.add_argument("--max-miss", type=float, default=0.01)
    ap.add_argument("--name", default="cal")
    args = ap.parse_args(argv)
    train, val = load(args.version)
    slices = standard_slices(train, val)
    langs = {k: v for k, v in slices.items() if k.startswith("language=")}
    results = {}
    with RunLog("calibrate-zorp-decide", args.name, config=vars(args), dataset=args.version) as log:
        for spec in args.runs:
            name, model = spec.split("/")
            work = data_root() / "runs" / f"zorp-decide-{name}"
            cy = np.array([json.loads(line)["label"] == "scam" for line in (work / "calib.jsonl").open()], int)
            cp = np.array([json.loads(line)["scam"] for line in (work / model / "calib_predictions.jsonl").open()])
            hp = np.array([json.loads(line)["scam"] for line in (work / model / "predictions.jsonl").open()])
            t = fit_temperature(logits(cp), cy)
            cp_t, hp_t = 1 / (1 + np.exp(-logits(cp) / t)), 1 / (1 + np.exp(-logits(hp) / t))
            lo, hi = band(cp_t, cy, args.max_fpr, args.max_miss)
            y = val.y
            results[spec] = {
                "calib_n": int(len(cy)), "temperature": round(t, 4), "lo": round(lo, 4), "hi": round(hi, 4),
                "holdout_ece_before": round(ece(hp, y), 4), "holdout_ece_after": round(ece(hp_t, y), 4),
                "calib_ece_before": round(ece(cp, cy), 4), "calib_ece_after": round(ece(cp_t, cy), 4),
                "holdout_with_band": with_band(hp_t, y, lo, hi),
                "holdout_at_half": with_band(hp_t, y, 0.5, 0.5),
                "per_language": {k: {"ece_before": round(ece(hp[m], y[m]), 4), "ece_after": round(ece(hp_t[m], y[m]), 4),
                                     **with_band(hp_t[m], y[m], lo, hi)} for k, m in langs.items() if m.sum() >= 30},
            }
            r = results[spec]
            print(f"{spec}: T={t:.2f} band [{lo:.3f}, {hi:.3f}) ECE {r['holdout_ece_before']:.4f}->{r['holdout_ece_after']:.4f} "
                  f"| band: unsure {r['holdout_with_band']['unsure_rate']:.3f} false alarms {r['holdout_with_band']['false_alarms']:.4f} "
                  f"scams caught {r['holdout_with_band']['scams_called_scam']:.3f} missed-as-safe {r['holdout_with_band']['scams_called_safe']:.4f}",
                  flush=True)
        log.set(results={k: {x: v[x] for x in ("temperature", "lo", "hi", "holdout_ece_after", "holdout_with_band")}
                         for k, v in results.items()})
    write_report(reports_dir() / f"calibrate-{args.name}-{args.version}.json",
                 {"version": args.version, "config": vars(args), "results": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
