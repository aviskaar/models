"""S1-A baseline: mmBERT-small fine-tuned as a plain scam-vs-legitimate classifier (task E3).

    python -m scamlens.baselines.mmbert [--epochs 3] [--lr 5e-5]

No question head, no decision primitives: this is the baseline the Track A
decision model has to beat (spec section 5.2). Runs on the Mac GPU (MPS).

The model is trained for a fixed number of epochs; validation is only
reported, never used to pick a checkpoint, because v0 has no separate test set.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from scamlens.runlog import RunLog
from scamlens.paths import data_root  # noqa: E402

os.environ.setdefault("HF_HOME", str(data_root() / "hf-cache"))

from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

from scamlens.eval.data import load, standard_slices, write_report  # noqa: E402
from scamlens.eval.metrics import latency_ms, sliced_report  # noqa: E402
from scamlens.paths import checkpoints_dir, reports_dir, runs_dir  # noqa: E402

MODEL_ID = "jhu-clsp/mmBERT-small"


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def batches(texts, labels, tok, batch_size, max_len, shuffle, rng):
    order = list(range(len(texts)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt")
        yield enc, torch.tensor([labels[j] for j in idx])


@torch.no_grad()
def predict(model, tok, texts, dev, max_len, batch_size=64) -> np.ndarray:
    model.eval()
    out = []
    # Sort by length for less padding, then restore order.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to(dev)
        out.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    p = np.empty(len(texts))
    p[order] = np.concatenate(out)
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default="bsb-v0")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="smoke test: use only the first N train and validation rows")
    ap.add_argument("--folds", type=int, default=0, help="with --fold: train on the other folds of train only")
    ap.add_argument("--fold", type=int, default=0, help="which train fold to leave out and score (0-based)")
    args = ap.parse_args(argv)
    name = f"mmbert-s1a-{args.version}-seed{args.seed}" + (f"-fold{args.fold}of{args.folds}" if args.folds else "")
    with RunLog('finetune-s1a', name, config=vars(args), dataset=args.version, seed=args.seed) as log:
        return _main(args, log)


def _main(args, log):
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = device()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = f"mmbert-s1a-{args.version}-{stamp}" + (f"-fold{args.fold}of{args.folds}" if args.folds else "")
    log_path = runs_dir() / f"{run_name}.jsonl"

    log.mark("load")
    train, val = load(args.version)
    if args.limit:
        train.records[:] = train.records[:args.limit]
        val.records[:] = val.records[:args.limit]
    held = []
    if args.folds:
        # Out-of-fold teacher: train without one group-disjoint fold of train and score that fold,
        # so every train message gets a probability from a model that never saw it (distillation).
        from scamlens.eval.data import group_fraction
        fr = group_fraction(train.records, "fold")
        keep = [int(f * args.folds) != args.fold for f in fr]
        held = [r for r, k in zip(train.records, keep) if not k]
        train.records[:] = [r for r, k in zip(train.records, keep) if k]
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=2).to(dev)
    n_params = sum(p.numel() for p in model.parameters())

    steps_per_epoch = math.ceil(len(train.texts) / args.batch_size)
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    y_train = train.y.tolist()

    log.mark("train")
    start, step = time.perf_counter(), 0
    with log_path.open("w") as step_log:
        for epoch in range(args.epochs):
            model.train()
            for enc, labels in batches(train.texts, y_train, tok, args.batch_size, args.max_len, True, rng):
                enc, labels = enc.to(dev), labels.to(dev)
                loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    rec = {"step": step, "epoch": epoch, "loss": round(loss.item(), 4),
                           "elapsed_s": round(time.perf_counter() - start, 1)}
                    step_log.write(json.dumps(rec) + "\n"), step_log.flush()
                    print(rec, flush=True)
            p_val = predict(model, tok, val.texts, dev, args.max_len)
            eps = 1e-7
            vloss = float(-np.mean(val.y * np.log(p_val + eps) + (1 - val.y) * np.log(1 - p_val + eps)))
            rec = {"epoch_end": epoch, "val_log_loss": round(vloss, 4), "elapsed_s": round(time.perf_counter() - start, 1)}
            step_log.write(json.dumps(rec) + "\n"), step_log.flush()
            print(rec, flush=True)
    train_s = time.perf_counter() - start

    log.mark("eval")
    report = sliced_report(p_val, val.y, standard_slices(train, val))

    def one(t):
        with torch.no_grad():
            enc = tok([t], truncation=True, max_length=args.max_len, return_tensors="pt").to(dev)
            model(**enc).logits.cpu()

    model.eval()
    report["model"] = {
        "name": "mmbert-small-s1a", "base": MODEL_ID, "dataset": args.version, "params": n_params,
        "params_non_embedding": n_params - model.get_input_embeddings().weight.numel(),
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "max_len": args.max_len,
        "seed": args.seed, "device": str(dev), "train_seconds": round(train_s, 1),
        "latency_mps_batch1": latency_ms(one, val.texts[:300]),
    }
    log.mark("save")
    log.set(train_rows=len(train.texts), val_rows=len(val.texts), steps=step, device=str(dev),
            params=n_params, train_rows_per_sec=round(len(train.texts) * args.epochs / train_s, 1),
            report=f"{run_name}.json")
    report["run"] = log.ref()
    out_dir = checkpoints_dir() / run_name
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    np.save(out_dir / "val_p_scam.npy", p_val)
    if held:
        p_held = predict(model, tok, [r["content"] for r in held], dev, args.max_len)
        with (out_dir / "oof_p_scam.jsonl").open("w") as f:
            for r, p in zip(held, p_held):
                f.write(json.dumps({"id": r["id"], "p_scam": round(float(p), 6)}) + "\n")
    write_report(reports_dir() / f"{run_name}.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
