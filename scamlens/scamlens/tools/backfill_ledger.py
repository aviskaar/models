"""Backfill the run ledger with sessions that ran before scamlens.runlog existed (30 Nov to 1 Dec).

    python -m scamlens.tools.backfill_ledger

Sources: the JSON reports (training seconds, parameters, latency), the run logs
(per-step elapsed time), and timings and costs recorded in this project's
notes for runs that wrote neither. Every record is marked "backfilled". Memory
is taken from scamlens.tools.memsample's file when the sampler was running at
the time; otherwise it is null with the reason. git state is not recoverable
for past runs and is recorded as unknown. Idempotent: records already in the
ledger (same kind, name and started) are skipped.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from scamlens.paths import configured_root, reports_dir, runs_dir
from scamlens.runlog import append, machine

UNMEASURED = "not measured: run predates the run ledger and the memory sampler"


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts))


def _sampled_peak(match: str, start: float, end: float) -> dict | None:
    path = runs_dir() / "memory-samples.jsonl"
    if not path.exists():
        return None
    peak = None
    for line in path.open():
        s = json.loads(line)
        t = time.mktime(time.strptime(s["ts"], "%Y-%m-%dT%H:%M:%S"))
        if start - 60 <= t <= end + 60 and all(part in s["command"] for part in match.split("&")):
            if peak is None or s["footprint_mb"] > peak["footprint_mb"]:
                peak = {"footprint_mb": s["footprint_mb"], "gpu_mb": s["gpu_mb"], "mps_driver_mb": None}
    return peak


def _record(kind, name, started, finished, phases, metrics, config=None, dataset=None, seed=None,
            memory=None, note=""):
    return {
        "kind": kind, "name": name, "status": "ok", "backfilled": True, "started": _iso(started),
        "finished": _iso(finished), "command": None, "config": config or {}, "dataset": dataset, "seed": seed,
        "git": "unknown: run predates the run ledger", "machine": MACHINE,
        "phases_seconds": phases, "wall_seconds": round(finished - started, 1) if finished > started else None,
        "metrics": metrics, "memory_peak": memory,
        "memory_note": ("macOS footprint sampled every 15 s by scamlens.tools.memsample" if memory else UNMEASURED)
                       + (f"; {note}" if note else ""),
    }


def from_reports() -> list[dict]:
    out = []
    for path in sorted(reports_dir().glob("*.json"), key=os.path.getmtime):
        r = json.loads(path.read_text())
        m = r.get("model", {})
        if "run" in r:  # written by a script that already logs itself
            continue
        finished = os.path.getmtime(path)
        train_s = m.get("train_seconds")
        name = path.stem
        if name.startswith("ngram"):
            kind, match = "baseline-ngram", "scamlens.baselines.ngram"
        elif name.startswith("mmbert"):
            kind, match = "finetune-s1a", f"scamlens.baselines.mmbert&{m.get('dataset')}"
        else:
            kind = "finetune-ndm"
            match = f"scamlens.ndm.train&{m.get('dataset')}" + (f"&--tag {m['tag']}" if m.get("tag") else "")
        # A report is written after evaluation; training ended before it. Wall time is unknown
        # beyond training, so the start is estimated as finish minus training only when nothing better exists.
        started = finished - (train_s or 0)
        lat = m.get("latency_mps_batch1") or m.get("latency_mps_batch1_all_questions") or m.get("latency")
        metrics = {k: m.get(k) for k in ("params", "params_non_embedding", "params_new_heads", "epochs", "lr",
                                          "batch_size", "device", "size_mb", "tag", "wordings", "weights",
                                          "frozen_embeddings") if m.get(k) is not None}
        metrics.update(report=path.name, train_seconds=train_s, latency_p95_ms=lat and round(lat["p95_ms"], 2),
                       val_overall=r.get("overall"))
        out.append(_record(kind, name, started, finished, {"train": train_s} if train_s else {}, metrics,
                           dataset=m.get("dataset"), seed=m.get("seed"),
                           memory=_sampled_peak(match, started, finished),
                           note="start estimated as report time minus training seconds; eval time not recorded"))
    return out


def from_notes() -> list[dict]:
    """Sessions that wrote no report, with the timings and costs recorded when they ran."""
    t = lambda s: time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))  # noqa: E731
    pre = (configured_root() / "pretrain")
    rows = [
        ("pretrain-corpus", "tok-v0", t("2026-11-30 21:51:00"), {"build": 119},
         json.loads((pre / "tok-v0" / "stats.json").read_text()) | {"process_exit": "hung, killed 1 Dec (fixed)"}),
        ("pretrain-corpus", "pt-v0", t("2026-11-30 23:06:00"), {"build": 542},
         json.loads((pre / "pt-v0" / "stats.json").read_text()) | {"process_exit": "hung, killed 1 Dec (fixed)"}),
        ("tokenizer-zorp", "tokenizer-v0 (stock pre-tokenizer)", t("2026-11-30 22:52:00"), {"train": 7.0},
         {"vocab_size": 16384, "chars_per_token_val": {"en": 3.62, "hi": 1.74, "hi-Latn": 3.25}, "superseded": True}),
        ("tokenizer-zorp", "tokenizer-v0", t("2026-11-30 23:00:00"), {"train": 7.0},
         {"vocab_size": 16384, "keep_combining_marks": True,
          "chars_per_token_val": {"en": 3.49, "hi": 3.07, "hi-Latn": 3.18}}),
        ("pretrain-zorp", "zorp-throughput", t("2026-12-01 00:10:00"), {"tokenize_corpus": 44, "train": 110},
         {"parameters": 18881920, "steps": 184, "tokens": 3014656, "tokens_per_sec": 28103.9,
          "final_train_loss": 7.1648, "final_val_loss": 7.1578, "effective_tflops": 3.2}),
        ("generate", "claude-cli pilot 1", t("2026-11-30 21:23:00"), {},
         {"calls": 20, "ok": 20, "messages": 160, "cost_usd_list_price": 0.60}),
        ("generate", "claude-cli pilot 2", t("2026-11-30 21:25:00"), {},
         {"calls": 14, "ok": 14, "messages": 112, "cost_usd_list_price": 0.40}),
        ("generate", "claude-cli run 1", t("2026-11-30 21:46:00"), {},
         {"calls": 815, "ok": 47, "failed": 768, "failed_reason": "Claude Code 5-hour usage limit",
          "messages": 376, "cost_usd_list_price": 1.31}),
        ("generate", "claude-cli run 2", t("2026-11-30 22:51:00"), {},
         {"calls": 768, "ok": 315, "failed": 453, "failed_reason": "Claude Code 5-hour usage limit",
          "messages": 2520, "cost_usd_list_price": 9.24}),
    ]
    return [_record(kind, name, start, start + sum(ph.values()), ph, metrics,
                    note="timing from the session's own output")
            for kind, name, start, ph, metrics in rows]


def main() -> int:
    ledger = runs_dir() / "ledger.jsonl"
    seen = set()
    if ledger.exists():
        for line in ledger.open():
            r = json.loads(line)
            seen.add((r["kind"], r["name"], r["started"]))
    added = 0
    for rec in from_notes() + from_reports():
        if (rec["kind"], rec["name"], rec["started"]) not in seen:
            append(rec)
            added += 1
    print(f"backfilled {added} records into {ledger}")
    return 0


MACHINE = machine()

if __name__ == "__main__":
    raise SystemExit(main())
