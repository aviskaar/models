"""Fine-tune Zorp checkpoints on the scam-or-safe question and score them on the holdout.

    python -m scamlens.pretrain.decide --name ft-v1 --runs 40m:causal 40m:bidirectional 20m:causal 20m:bidirectional

Each run is Zorp's mlx_decide.py: the whole pretrained model plus a new head,
trained on the BharatScamBench train split for a fixed number of epochs, then
scored on the 4,352 holdout messages at a 0.5 threshold, with no choice made on
the holdout. The table is the one the zero-shot and probe bench reported
(scamlens.pretrain.probe), so the rows line up. Latency is single-message
p50/p95 on the GPU, measured at the end of each run.

With --calib-fraction F, a share of the train split is held back as a
calibration set before training: whole groups at a time (an adversarial
template or generated grid cell, otherwise a message and its near-copies,
with augmented copies kept beside their parent), so calibration messages are
as new to the model as the holdout is. The model scores it after training and
scamlens.pretrain.calibrate fits on it; the holdout still decides nothing.

Like the probe, this trains on every train source, including ones Track B's
released weights cannot use until task A4 clears them.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from scamlens.eval.data import load, standard_slices, write_report
from scamlens.paths import data_root, reports_dir
from scamlens.pretrain.probe import TOKENIZER, _scores
from scamlens.pretrain.zorp_run import ZORP_PY, ZORP_TRAIN
from scamlens.runlog import RunLog

CHECKPOINTS = {
    "20m": Path("/Volumes/<drive>/scamlens/runs/zorp-sanity-20m/step_30518"),
    "40m": Path("/Volumes/<drive>/scamlens/runs/zorp-pt-40m/step_30518"),
    # 40M after continued pretraining on bsb-v3 train messages (calibration groups excluded), no labels.
    "40m-dapt": Path("/Volumes/<drive>/scamlens/runs/zorp-dapt-40m-v3/step_245"),
}


def calib_split(records: list[dict], fraction: float) -> tuple[list[dict], list[dict]]:
    """Train records split into (fit, calibration) by group, so no near-copy straddles the two."""
    from scamlens.eval.data import group_fraction
    fit, cal = [], []
    for r, f in zip(records, group_fraction(records, "calib")):
        (cal if f < fraction else fit).append(r)
    return fit, cal


def _write(path: Path, records: list[dict], teacher: dict[str, float] | None = None) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            label = "scam" if r["label"] == "fraudulent" else "safe"
            row = {"text": r["content"], "label": label}
            if teacher and r["id"] in teacher:
                row["teacher"] = {"scam": teacher[r["id"]], "safe": round(1 - teacher[r["id"]], 6)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_teacher(pattern: str) -> dict[str, float]:
    """Out-of-fold P(scam) per train id, from scamlens.baselines.mmbert --folds runs."""
    import glob
    out = {}
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            row = json.loads(line)
            out[row["id"]] = row["p_scam"]
    if not out:
        raise SystemExit(f"no teacher probabilities match {pattern}")
    return out


def run_one(key: str, ckpt: Path, attention: str, work: Path, args) -> dict:
    out = work / f"{key}-{attention}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(ZORP_PY), str(ZORP_TRAIN / "mlx_decide.py"), "--checkpoint", str(ckpt),
           "--tokenizer-dir", str(TOKENIZER), "--train", str(work / "train.jsonl"), "--eval", str(work / "val.jsonl"),
           *(["--also-predict", str(work / "calib.jsonl"), "--also-predictions", str(out / "calib_predictions.jsonl")]
             if (work / "calib.jsonl").exists() else []),
           "--out", str(out), "--predictions", str(out / "predictions.jsonl"), "--attention", attention,
           "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
           "--learning-rate", str(args.learning_rate), "--seed", str(args.seed), "--latency", "300",
           *(["--distill-weight", str(args.distill_weight)] if args.teacher else [])]
    config = {"checkpoint": str(ckpt), "attention": attention, "epochs": args.epochs, "batch_size": args.batch_size,
              "calib_fraction": args.calib_fraction, "teacher": args.teacher, "distill_weight": args.distill_weight,
              "drop_noisy": args.drop_noisy, "folds": args.folds, "fold": args.fold, "base": str(args.base or ""),
              "learning_rate": args.learning_rate, "seed": args.seed, "version": args.version}
    with RunLog("finetune-zorp-decide", f"{args.name}/{key}-{attention}", config=config, dataset=args.version,
                seed=args.seed) as log:
        log.mark("train")
        with (out / "events.jsonl").open("w") as events, (out / "stderr.log").open("w") as err:
            proc = subprocess.Popen(cmd, stdout=events, stderr=err)
            log.watch(proc.pid)
            if proc.wait() != 0:
                raise RuntimeError(f"mlx_decide.py failed for {key}-{attention}; see {out / 'stderr.log'}")
        events = [json.loads(line) for line in (out / "events.jsonl").open()]
        done = events[-1]
        epochs = [e for e in events if e["type"] == "epoch"]
        log.set(seconds=done["seconds"], mlx_peak_memory_gb=done["peak_memory_gb"], latency=done["latency"],
                epochs=epochs, run_dir=str(out))
    p = np.array([json.loads(line)["scam"] for line in (out / "predictions.jsonl").open()])
    return {"p": p, "seconds": done["seconds"], "peak_memory_gb": done["peak_memory_gb"],
            "latency": done["latency"], "epochs": epochs, "run_dir": str(out)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="ft-v1")
    ap.add_argument("--runs", nargs="+", default=["40m:causal", "40m:bidirectional", "20m:causal", "20m:bidirectional"])
    ap.add_argument("--version", default="bsb-v2")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib-fraction", type=float, default=0.0)
    ap.add_argument("--folds", type=int, default=0, help="cross-fitting: with --fold, train on the other folds "
                    "(the teacher's group partition) and score the left-out fold as the calibration set")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--base", type=Path, help="pretrained checkpoint to start from, overriding the run's size key")
    ap.add_argument("--teacher", help="glob of out-of-fold teacher files (oof_p_scam.jsonl)")
    ap.add_argument("--distill-weight", type=float, default=0.5)
    ap.add_argument("--drop-noisy", type=float, default=0.0,
                    help="with --teacher: leave out train messages whose out-of-fold teacher P(scam) differs "
                         "from the label by more than this (likely label errors); 0 keeps all")
    args = ap.parse_args(argv)

    train, val = load(args.version)
    slices = standard_slices(train, val)
    work = data_root() / "runs" / f"zorp-decide-{args.name}"
    work.mkdir(parents=True, exist_ok=True)
    teacher = load_teacher(args.teacher) if args.teacher else None
    if teacher:
        covered = sum(r["id"] in teacher for r in train.records)
        print(f"teacher: {covered} of {len(train.records)} train messages have an out-of-fold probability", flush=True)
    pool = train.records
    if teacher and args.drop_noisy:
        def noisy(r):
            y1 = 1.0 if r["label"] == "fraudulent" else 0.0
            return r["id"] in teacher and abs(teacher[r["id"]] - y1) > args.drop_noisy
        dropped = [r for r in pool if noisy(r)]
        pool = [r for r in pool if not noisy(r)]
        print(f"drop-noisy {args.drop_noisy}: {len(dropped)} train messages left out", flush=True)
    if args.folds:
        from scamlens.eval.data import group_fraction
        infold = [int(f * args.folds) == args.fold for f in group_fraction(train.records, "fold")]
        cal = [r for r, k in zip(train.records, infold) if k]
        cal_ids = {r["id"] for r in cal}
        fit = [r for r in pool if r["id"] not in cal_ids]
        _write(work / "train.jsonl", fit, teacher)
        _write(work / "calib.jsonl", cal)
        (work / "calib_ids.json").write_text(json.dumps([r["id"] for r in cal]))
        print(f"fold {args.fold} of {args.folds}: {len(cal)} train messages left out and scored", flush=True)
    elif args.calib_fraction > 0:
        fit, cal = calib_split(train.records, args.calib_fraction)
        cal_ids = {r["id"] for r in cal}
        fit = [r for r in pool if r["id"] not in cal_ids]
        _write(work / "train.jsonl", fit, teacher)
        _write(work / "calib.jsonl", cal)
        print(f"calibration split: {len(cal)} of {len(train.records)} train messages held back", flush=True)
    else:
        _write(work / "train.jsonl", pool, teacher)
    _write(work / "val.jsonl", val.records)

    results = {}
    for spec in args.runs:
        key, attention = spec.split(":")
        r = run_one(key, args.base or CHECKPOINTS[key], attention, work, args)
        results[f"{key}-{attention}"] = {"scores": _scores(r.pop("p"), val.y, slices), **r}
        o = results[f"{key}-{attention}"]["scores"]["slices"]["overall"]
        print(f"{key}-{attention}: acc {o['accuracy']:.3f} macroF1 {o['macro_f1']:.3f} recall {o['recall_scam']:.3f} "
              f"FPR {o['fpr_legit']:.3f} AUC {o['roc_auc']:.4f} R@1% {results[f'{key}-{attention}']['scores']['recall_at_1pct_fpr']:.3f} "
              f"| {r['seconds']:.0f} s, peak {r['peak_memory_gb']} GB, p95 {r['latency']['p95_ms']} ms", flush=True)
    write_report(reports_dir() / f"decide-{args.name}-{args.version}.json",
                 {"version": args.version, "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "results": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
