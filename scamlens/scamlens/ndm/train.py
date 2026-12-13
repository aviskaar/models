"""Train and evaluate the NDM-style decision model on mmBERT-small (ADR-025 prototype, Track A).

    python -m scamlens.ndm.train [--epochs 1]

Questions with labels in BharatScamBench v0:
  verdict   Choice  scam / legitimate                         every row
  category  Choice  the 12 taxonomy categories                every row
  urgency   Noul    IMC "time_urgency" lure                   IMC rows only
  reward    Noul    IMC "need_and_greed" lure                 IMC rows only

Each question and option has two training wordings and one held-out wording.
Evaluation reports the verdict on the same validation slices as the S1-A
baseline, plus the checks this design is for:
  - option order: verdict and category probabilities under reversed/shuffled options
  - isolation: verdict asked alone vs with every other question
  - held-out wording: questions and options phrased in a way never trained on
  - unseen question: a yes/no "is this a scam?" never trained, scored against the verdict labels
Loss is log-loss + Brier for every primitive (proper scoring rules).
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

from scamlens.runlog import RunLog
from scamlens.paths import data_root

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HOME", str(data_root() / "hf-cache"))

from scamlens.data.importers import origin  # noqa: E402
from scamlens.eval.data import load, standard_slices, write_report  # noqa: E402
from scamlens.eval.metrics import binary_report, latency_ms, sliced_report  # noqa: E402
from scamlens.ndm.model import NDM  # noqa: E402
from scamlens.ndm.serialize import Question, pack  # noqa: E402
from scamlens.paths import checkpoints_dir, reports_dir, runs_dir  # noqa: E402

MODEL_ID = "jhu-clsp/mmBERT-small"

VERDICT = {
    "train": [("Is this message a scam or a legitimate message?", ("a scam or fraud attempt", "a genuine, legitimate message")),
              ("Which best describes this message?", ("fraudulent", "legitimate")),
              ("Should the person who received this trust it?", ("no, it is a scam", "yes, it is genuine")),
              ("Is the sender trying to deceive the reader?", ("yes, this is fraud", "no, this is an honest message")),
              ("Classify this SMS or chat message.", ("scam", "not a scam"))],
    "heldout": [("What is this message, really?", ("an attempt to cheat the reader", "an ordinary, honest message"))],
}
CATEGORY_KEYS = ["upi_payment_fraud", "otp_credential_theft", "banking_impersonation", "government_impersonation",
                 "employment_scam", "investment_fraud", "delivery_parcel_scam", "tech_support_scam",
                 "social_engineering", "phishing_malicious_link", "legitimate", "unknown"]
CATEGORY = {
    "train": [("Which kind of message is this?",
               ("UPI or payment fraud", "OTP or password theft", "fake bank message", "fake government or utility notice",
                "job scam", "investment scam", "fake delivery or parcel problem", "fake tech support",
                "manipulation or prize scam", "phishing link or malicious app", "legitimate message",
                "not enough information")),
              ("What category does this message belong to?",
               ("payment fraud", "credential theft", "banking impersonation", "government impersonation",
                "employment fraud", "investment fraud", "parcel scam", "tech-support scam", "social engineering",
                "malicious link", "genuine message", "unclear")),
              ("What is the sender pretending or trying to do?",
               ("get a UPI payment or approval", "steal a one-time password or PIN", "pose as a bank",
                "pose as a government office or utility", "offer a fake job", "sell a fake investment",
                "charge a fake delivery fee", "pose as customer support", "play on emotions or promise a prize",
                "send the reader to a harmful link or app", "nothing, it is a normal message", "impossible to say")),
              ("Pick the scam type, if any.",
               ("UPI scam", "OTP scam", "bank KYC scam", "government notice scam", "job scam", "investment scam",
                "courier scam", "support scam", "lottery or family emergency scam", "phishing link", "no scam",
                "unknown"))],
    "heldout": [("How would you classify this text?",
                 ("someone tricking you into paying by UPI", "someone after your OTP or PIN",
                  "a message pretending to be your bank", "a message pretending to be the government",
                  "a fake job offer", "a too-good-to-be-true investment", "a fake courier or customs fee",
                  "a fake support agent", "an emotional or lottery trick", "a dangerous link or app",
                  "a normal, honest message", "can't tell"))],
}
NOUL = {
    "urgency": {"train": ["Does the message pressure the reader to act quickly or face a loss?",
                          "Is there a deadline or threat in this message?"],
                "heldout": ["Is the reader being rushed?"], "signal": "time_urgency"},
    "reward": {"train": ["Does the message promise money, a prize or an unusually good deal?",
                         "Is the reader offered a reward?"],
               "heldout": ["Is the reader offered something too good to be true?"], "signal": "need_and_greed"},
}
UNSEEN_NOUL = "Is this message a scam?"


VERDICT_ONLY = False  # set by --verdict-only: train the verdict question alone (ablation)


def questions_for(record: dict, rng: random.Random, wording: str = "train", shuffle: bool = True):
    """(questions, targets) for one record. Targets: option index for Choice, 0/1 for Noul."""
    qs, ys = [], []
    text, opts = rng.choice(VERDICT[wording])
    order = list(range(2))
    if shuffle:
        rng.shuffle(order)
    qs.append(Question("choice", text, tuple(opts[k] for k in order)))
    ys.append(order.index(0 if record["label"] == "fraudulent" else 1))
    if VERDICT_ONLY:
        return qs, ys

    text, opts = rng.choice(CATEGORY[wording])
    order = list(range(len(opts)))
    if shuffle:
        rng.shuffle(order)
    qs.append(Question("choice", text, tuple(opts[k] for k in order)))
    ys.append(order.index(CATEGORY_KEYS.index(record["category"])))

    if origin(record) == "imc2025":
        for spec in NOUL.values():
            qs.append(Question("noul", rng.choice(spec[wording])))
            ys.append(int(spec["signal"] in record["manipulation_signals"]))
    return qs, ys


def loss_for(answers, targets, weights=None):
    """Mean of per-question log-loss + Brier. `weights` follows the question order
    (verdict, category, then the Noul questions); missing weights count as 1."""
    total, norm = 0.0, 0.0
    weights = weights or []
    for k, (a, y) in enumerate(zip(answers, targets)):
        w = weights[k] if k < len(weights) else 1.0
        if a.dim() == 0:  # noul logit
            p = torch.sigmoid(a)
            t = torch.tensor(float(y), device=a.device)
            total = total + w * (torch.nn.functional.binary_cross_entropy_with_logits(a, t) + (p - t) ** 2)
        else:
            probs = a.exp()
            onehot = torch.zeros_like(probs)
            onehot[y] = 1
            total = total + w * (-a[y] + ((probs - onehot) ** 2).sum())
        norm += w
    return total / norm


@torch.no_grad()
def answer(model, records, make_questions, batch_size=32):
    model.eval()
    out = []
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        packs = [pack(model.encode_text, model.marker_ids, r["content"], make_questions(r)) for r in chunk]
        out.extend([[a.float().cpu() for a in ans] for ans in model(packs)])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default="bsb-v0")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="smoke test: use only the first N train and validation rows")
    ap.add_argument("--verdict-weight", type=float, default=1.0)
    ap.add_argument("--category-weight", type=float, default=1.0)
    ap.add_argument("--noul-weight", type=float, default=1.0)
    ap.add_argument("--wordings", type=int, default=2, help="training wordings per question to sample from")
    ap.add_argument("--unfreeze-embeddings", action="store_true")
    ap.add_argument("--verdict-only", action="store_true", help="ablation: train only the verdict question")
    ap.add_argument("--tag", default="", help="label for this experiment in the run name")
    args = ap.parse_args(argv)
    global VERDICT_ONLY
    VERDICT_ONLY = args.verdict_only
    with RunLog('finetune-ndm', f"ndm-{args.tag or 'base'}-{args.version}-seed{args.seed}", config=vars(args), dataset=args.version, seed=args.seed) as log:
        return _main(args, log)


def _main(args, log):
    for table in (VERDICT, CATEGORY):
        table["train"] = table["train"][:args.wordings]
    for spec in NOUL.values():
        spec["train"] = spec["train"][:args.wordings]
    weights = [args.verdict_weight, args.category_weight, args.noul_weight, args.noul_weight]

    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log.mark("load")
    train, val = load(args.version)
    if args.limit:
        train.records[:] = train.records[:args.limit]
        val.records[:] = val.records[:args.limit]
    model = NDM.from_pretrained(MODEL_ID, freeze_embeddings=not args.unfreeze_embeddings).to(dev)
    emb = model.backbone.get_input_embeddings().weight
    heads = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    body = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p is not emb]
    # The embedding table is frozen by a gradient hook except the marker rows; it gets no weight
    # decay, because AdamW's decoupled decay would otherwise still shrink the frozen rows.
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr},
                             {"params": [emb], "lr": args.lr, "weight_decay": 0.0},
                             {"params": heads, "lr": args.head_lr}], weight_decay=0.01)
    steps = math.ceil(len(train.records) / args.batch_size) * args.epochs
    from transformers import get_linear_schedule_with_warmup
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run = f"ndm-mmbert-small-{args.version}-{args.tag + '-' if args.tag else ''}{stamp}"
    log.mark("train")
    start, step = time.perf_counter(), 0
    with (runs_dir() / f"{run}.jsonl").open("w") as step_log:
        for epoch in range(args.epochs):
            model.train()
            order = list(range(len(train.records)))
            rng.shuffle(order)
            for i in range(0, len(order), args.batch_size):
                recs = [train.records[j] for j in order[i:i + args.batch_size]]
                qy = [questions_for(r, rng) for r in recs]
                packs = [pack(model.encode_text, model.marker_ids, r["content"], q) for r, (q, _) in zip(recs, qy)]
                outs = model(packs)
                loss = sum(loss_for(a, y, weights) for a, (_, y) in zip(outs, qy)) / len(recs)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    rec = {"step": step, "of": steps, "loss": round(loss.item(), 4),
                           "elapsed_s": round(time.perf_counter() - start, 1)}
                    step_log.write(json.dumps(rec) + "\n"), step_log.flush()
                    print(rec, flush=True)
    train_s = time.perf_counter() - start

    log.mark("eval")
    # ---------------------------------------------------------------- evaluation
    fixed = random.Random(123)
    recs = val.records
    y = val.y

    def verdict_only(wording, order=(0, 1)):
        text, opts = VERDICT[wording][0]
        return lambda r: [Question("choice", text, tuple(opts[k] for k in order))]

    def p_scam(answers, order=(0, 1)):
        return np.array([a[0].exp()[order.index(0)].item() for a in answers])

    p_a = p_scam(answer(model, recs, verdict_only("train")))
    p_rev = p_scam(answer(model, recs, verdict_only("train", (1, 0))), (1, 0))
    p_held = p_scam(answer(model, recs, verdict_only("heldout")))

    def with_everything(r):
        q, _ = questions_for(r, random.Random(0), "train", shuffle=False)
        text, opts = VERDICT["train"][0]
        return [Question("choice", text, opts)] + q[1:] + [Question("noul", s["train"][0]) for s in NOUL.values()]
    p_all = p_scam(answer(model, recs, with_everything))

    def category_acc(wording, shuffle):
        r2 = random.Random(7)
        def make(r):
            text, opts = CATEGORY[wording][0]
            order = list(range(len(opts)))
            if shuffle:
                r2.shuffle(order)
            make.orders.append(order)
            return [Question("choice", text, tuple(opts[k] for k in order))]
        make.orders = []
        ans = answer(model, recs, make)
        pred = [order[int(a[0].argmax())] for a, order in zip(ans, make.orders)]
        truth = [CATEGORY_KEYS.index(r["category"]) for r in recs]
        probs_true = [a[0].exp()[order.index(t)].item() for a, order, t in zip(ans, make.orders, truth)]
        return float(np.mean(np.array(pred) == np.array(truth))), np.array(probs_true)

    cat_acc, cat_p = category_acc("train", shuffle=False)
    cat_acc_shuf, cat_p_shuf = category_acc("train", shuffle=True)
    cat_acc_held, _ = category_acc("heldout", shuffle=False)

    unseen = answer(model, recs, lambda r: [Question("noul", UNSEEN_NOUL)])
    p_unseen = np.array([torch.sigmoid(a[0]).item() for a in unseen])

    imc = [i for i, r in enumerate(recs) if origin(r) == "imc2025"]
    noul_report = {}
    for name, spec in NOUL.items():
        ans = answer(model, [recs[i] for i in imc], lambda r, s=spec: [Question("noul", s["train"][0])])
        p = np.array([torch.sigmoid(a[0]).item() for a in ans])
        t = np.array([int(spec["signal"] in recs[i]["manipulation_signals"]) for i in imc])
        noul_report[name] = {"n": len(t), "positive_rate": float(t.mean()),
                             "accuracy": float(((p >= 0.5) == t).mean()), "brier": float(((p - t) ** 2).mean())}

    report = sliced_report(p_a, y, standard_slices(train, val))
    adv = np.array([origin(r) == "synthetic:adversarial" for r in recs])
    report["ndm_checks"] = {
        "option_order_max_abs_diff_verdict": float(np.abs(p_a - p_rev).max()),
        "option_order_max_abs_diff_category_true_prob": float(np.abs(cat_p - cat_p_shuf).max()),
        "isolation_max_abs_diff_verdict_alone_vs_all_questions": float(np.abs(p_a - p_all).max()),
        "heldout_wording_verdict": binary_report(p_held, y),
        "heldout_wording_verdict_adversarial": binary_report(p_held[adv], y[adv]),
        "category_accuracy": cat_acc, "category_accuracy_shuffled": cat_acc_shuf,
        "category_accuracy_heldout_wording": cat_acc_held,
        "unseen_noul_is_scam": binary_report(p_unseen, y),
        "noul_imc_only": noul_report,
    }

    model.eval()
    one_all = lambda t: model([pack(model.encode_text, model.marker_ids, t, with_everything({"content": t, "label": "legitimate", "category": "legitimate", "id": "bsb-uci-x", "manipulation_signals": []}))])  # noqa: E731
    one_verdict = lambda t: model([pack(model.encode_text, model.marker_ids, t, verdict_only("train")(None))])  # noqa: E731
    with torch.no_grad():
        report["model"] = {
            "name": "ndm-mmbert-small", "base": MODEL_ID, "dataset": args.version, "epochs": args.epochs,
            "tag": args.tag, "weights": weights, "wordings": args.wordings,
            "frozen_embeddings": not args.unfreeze_embeddings,
            "params": sum(p.numel() for p in model.parameters()),
            "params_new_heads": sum(p.numel() for p in heads), "train_seconds": round(train_s, 1),
            "latency_mps_batch1_verdict_only": latency_ms(one_verdict, val.texts[:200]),
            "latency_mps_batch1_all_questions": latency_ms(one_all, val.texts[:200]),
        }
    log.mark("save")
    log.set(train_rows=len(train.records), val_rows=len(val.records), steps=step, device=str(dev),
            params=report["model"]["params"], train_rows_per_sec=round(len(train.records) * args.epochs / train_s, 1),
            report=f"{run}.json")
    report["run"] = log.ref()
    out = checkpoints_dir() / run
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    write_report(reports_dir() / f"{run}.json", report)
    print(json.dumps(report["ndm_checks"] | {"overall": report["overall"], "model": report["model"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
