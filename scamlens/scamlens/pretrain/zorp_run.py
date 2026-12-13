"""Run Zorp RL Studio's training scripts with a run-ledger record (for the paper).

    python -m scamlens.pretrain.zorp_run pretrain RUN_DIR            # RUN_DIR/config.json -> Zorp mlx_train.py
    python -m scamlens.pretrain.zorp_run pretrain RUN_DIR --resume latest   # or --resume RUN_DIR/step_N
    python -m scamlens.pretrain.zorp_run tokenizer --corpus C --out D --vocab 16384 [--keep-combining-marks]
    python -m scamlens.pretrain.zorp_run backfill-pretrain RUN_DIR --started ISO --pid PID
    python -m scamlens.pretrain.zorp_run eval CHECKPOINT --data HELDOUT.jsonl --out REPORT.json
    python -m scamlens.pretrain.zorp_run check CHECKPOINT [--data HELDOUT.jsonl]   # score + compare with earlier runs

Every `pretrain` ends with `check` on its last checkpoint (unless --no-check): the
checkpoint is scored on the standard held-out set and compared, part by part, with
the best any earlier run scored on the same set (reports/zorp-lm-scoreboard.jsonl).
Bits per character is compared, which does not depend on the tokenizer. A held-out
part more than CHECK_TOLERANCE_BPC worse than the best is a regression: it is
reported, recorded, and the command exits 2. Nothing is deleted or rolled back.

The work runs in Zorp's own training environment (~/.zorp/training-env), as the
RL Studio supervisor would run it. This wrapper only times it, samples the
child process's memory, summarises Zorp's event stream and writes the ledger
record. `backfill-pretrain` builds the record for a run that was launched
without the wrapper, from its events and the memory sampler's file.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scamlens.paths import configured_root, data_root, reports_dir, runs_dir
from scamlens.runlog import RunLog, append, git_state, machine

ZORP_PY = Path.home() / ".zorp" / "training-env" / "bin" / "python"
ZORP_TRAIN = Path(__file__).resolve().parents[3].parent / "zorp" / "zorp-train" / "python"
DEFAULT_CHECK_DATA = configured_root() / "pretrain" / "eval-v1" / "heldout.jsonl"
CHECK_TOLERANCE_BPC = 0.01


def summarize_events(path: Path) -> dict:
    """Step count, tokens, throughput, losses and memory from a Zorp events.jsonl."""
    init, steps, samples, checkpoints = None, [], [], []
    for line in path.open():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = e.get("type")
        if kind == "init":
            init = e
        elif kind == "step":
            steps.append(e)
        elif kind == "sample":
            samples.append(e)
        elif kind == "checkpoint":
            checkpoints.append(e)
    last = steps[-1] if steps else {}
    vals = [s for s in steps if "val_loss" in s]
    return {
        "parameters": init and init.get("parameters"), "data": init and init.get("data"),
        "corpus_tokens": init and init.get("corpus_tokens"), "val_tokens": init and init.get("val_tokens"),
        "encode_seconds": init and init.get("encode_seconds"), "token_cache_hit": init and init.get("token_cache_hit"),
        "resumed_from_step": init and init.get("resumed_from_step"),
        "steps": last.get("step"), "tokens": last.get("tokens"), "tokens_per_sec": last.get("tok_per_sec"),
        "final_train_loss": last.get("loss"), "final_val_loss": vals[-1]["val_loss"] if vals else None,
        "val_loss_curve": [[s["step"], s["val_loss"]] for s in vals],
        "zorp_peak_memory_gb": max((s.get("peak_memory_gb") or 0 for s in steps), default=None) or None,
        "zorp_cache_memory_gb": max((s.get("cache_memory_gb") or 0 for s in steps), default=None) or None,
        "samples": len(samples), "last_sample": samples[-1]["output"] if samples else None,
        "checkpoints": [c["path"] for c in checkpoints],
    }


def latest_resumable(run_dir: Path) -> Path:
    """The highest step_N in run_dir that saved optimizer state (written by Zorp since resume support)."""
    ok = [d for d in run_dir.glob("step_*") if (d / "optimizer.safetensors").exists()
          and (d / "train_state.json").exists()]
    if not ok:
        raise SystemExit(f"no resumable checkpoint in {run_dir}")
    return max(ok, key=lambda d: int(d.name.split("_")[1]))


def pretrain(run_dir: Path, resume: str | None = None, run_check: bool = True,
             check_data: Path = DEFAULT_CHECK_DATA) -> int:
    cfg = json.loads((run_dir / "config.json").read_text())
    name, mode, config_name = run_dir.name, "w", "config.json"
    if resume:
        ckpt = latest_resumable(run_dir) if resume == "latest" else Path(resume)
        cfg["resume_from"] = str(ckpt.resolve())
        # The run's own config.json stays as launched; each resume gets its own beside it.
        config_name = f"config.resume-{ckpt.name}.json"
        (run_dir / config_name).write_text(json.dumps(cfg, indent=2) + "\n")
        name, mode = f"{run_dir.name}/resume-{ckpt.name}", "a"
    with RunLog("pretrain-zorp", name, config=cfg, dataset=Path(cfg.get("dataset_path", "")).parent.name,
                sample_every=15) as log:
        log.mark("train")
        with (run_dir / "events.jsonl").open(mode) as events, (run_dir / "stderr.log").open(mode) as err:
            proc = subprocess.Popen([str(ZORP_PY), str(ZORP_TRAIN / "mlx_train.py"), "--config", config_name],
                                    cwd=run_dir, stdout=events, stderr=err)
            log.watch(proc.pid)
            code = proc.wait()
        log.set(**summarize_events(run_dir / "events.jsonl"), exit_code=code)
        if code != 0:
            raise RuntimeError(f"Zorp mlx_train.py exited with {code}")
    if not run_check:
        return 0
    row = check(last_checkpoint(run_dir), check_data, Path(cfg["tokenizer_dir"]))
    return 2 if row["status"] == "regressed" else 0


def tokenizer(corpus: Path, out: Path, vocab: int, keep_marks: bool, specials: list[str]) -> int:
    from tokenizers import Tokenizer

    from scamlens.eval.data import load

    config = {"corpus": str(corpus), "out": str(out), "vocab_size": vocab, "keep_combining_marks": keep_marks,
              "special_tokens": specials}
    with RunLog("tokenizer-zorp", out.name, config=config, dataset=corpus.parent.name) as log:
        log.mark("train")
        cmd = [str(ZORP_PY), str(ZORP_TRAIN / "train_bpe.py"), "--dataset", str(corpus), "--output", str(out),
               "--vocab-size", str(vocab)] + (["--keep-combining-marks"] if keep_marks else []) + \
              ["--special-tokens", *specials]
        proc = subprocess.Popen(cmd)
        log.watch(proc.pid)
        if proc.wait() != 0:
            raise RuntimeError("Zorp train_bpe.py failed")
        log.mark("eval")
        tok = Tokenizer.from_file(str(out / "tokenizer.json"))
        _, val = load("bsb-v2")
        cpt = {}
        for lang in ("en", "hi", "hi-Latn"):
            texts = [r["content"] for r in val.records if r["language"] == lang]
            cpt[lang] = round(sum(map(len, texts)) / sum(len(tok.encode(t).ids) for t in texts), 3)
        log.set(corpus_bytes=corpus.stat().st_size, chars_per_token_validation_bsb_v2=cpt)
    return 0


def evaluate(checkpoint: Path, data: Path, out: Path, tokenizer_dir: Path, group_by: list[str]) -> int:
    """Per-group held-out loss from Zorp's mlx_eval.py, with a ledger record."""
    config = {"checkpoint": str(checkpoint), "data": str(data), "tokenizer_dir": str(tokenizer_dir),
              "group_by": group_by}
    with RunLog("eval-zorp-lm", f"{checkpoint.parent.name}/{checkpoint.name}", config=config,
                dataset=data.parent.name) as log:
        log.mark("score")
        cmd = [str(ZORP_PY), str(ZORP_TRAIN / "mlx_eval.py"), "--checkpoint", str(checkpoint),
               "--tokenizer-dir", str(tokenizer_dir), "--data", str(data), "--out", str(out)]
        for g in group_by:
            cmd += ["--group-by", g]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
        log.watch(proc.pid)
        if proc.wait() != 0:
            raise RuntimeError("Zorp mlx_eval.py failed")
        result = json.loads(out.read_text())
        log.set(report=str(out), mlx_peak_memory_gb=result["peak_memory_gb"], groups=result["groups"])
    return 0


def last_checkpoint(run_dir: Path) -> Path:
    steps = [d for d in run_dir.glob("step_*") if (d / "model.safetensors").exists()]
    if not steps:
        raise SystemExit(f"no checkpoint in {run_dir}")
    return max(steps, key=lambda d: int(d.name.split("_")[1]))


def compare(held: dict[str, float], board: list[dict], data: str) -> dict:
    """Each held-out group's bits per character against the best earlier score on the same data."""
    best: dict[str, tuple[float, str]] = {}
    for row in board:
        if row["data"] != data:
            continue
        for group, bpc in row["heldout_bpc"].items():
            if group not in best or bpc < best[group][0]:
                best[group] = (bpc, row["checkpoint"])
    deltas, regressions = {}, []
    for group, bpc in held.items():
        if group in best:
            deltas[group] = round(bpc - best[group][0], 4)
            if bpc > best[group][0] + CHECK_TOLERANCE_BPC:
                regressions.append({"group": group, "bpc": bpc, "best": best[group][0], "best_checkpoint": best[group][1]})
    return {"compared_with": len({b[1] for b in best.values()}), "delta_vs_best": deltas, "regressions": regressions}


def check(checkpoint: Path, data: Path, tokenizer_dir: Path) -> dict:
    """Score a checkpoint on the standard held-out set and compare it with every earlier run."""
    checkpoint = checkpoint.resolve()
    out = reports_dir() / f"zorp-lm-{checkpoint.parent.name}-{checkpoint.name}-{data.parent.name}.json"
    evaluate(checkpoint, data, out, tokenizer_dir, ["part", "split"])
    groups = json.loads(out.read_text())["groups"]
    held = {k: v["bits_per_char"] for k, v in groups.items() if "split=heldout" in k}
    board_path = reports_dir() / "zorp-lm-scoreboard.jsonl"
    board = [json.loads(line) for line in board_path.open()] if board_path.exists() else []
    board = [r for r in board if r["checkpoint"] != str(checkpoint)]  # re-checking a checkpoint is not a comparison
    verdict = compare(held, board, str(data))
    row = {"checkpoint": str(checkpoint), "data": str(data), "report": str(out), "heldout_bpc": held,
           "tolerance_bpc": CHECK_TOLERANCE_BPC, **verdict,
           "status": "regressed" if verdict["regressions"] else ("first" if not verdict["compared_with"] else "ok")}
    with board_path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"check {checkpoint.parent.name}/{checkpoint.name} on {data.parent.name}: {row['status']}")
    for group, bpc in sorted(held.items()):
        delta = verdict["delta_vs_best"].get(group)
        print(f"  {group:32s} {bpc:.4f} bits/char" + (f"  ({delta:+.4f} vs best)" if delta is not None else ""))
    for r in verdict["regressions"]:
        print(f"  REGRESSION {r['group']}: {r['bpc']:.4f} > best {r['best']:.4f} ({r['best_checkpoint']})")
    return row


def backfill_pretrain(run_dir: Path, started: str, pid: int) -> int:
    """Ledger record for a Zorp run launched without this wrapper (the 1 Dec sanity run)."""
    events = run_dir / "events.jsonl"
    summary = summarize_events(events)
    samples = [json.loads(line) for line in (runs_dir() / "memory-samples.jsonl").open()
               if json.loads(line).get("pid") == pid]
    import os
    import time
    finished = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(os.path.getmtime(events)))
    t0 = time.mktime(time.strptime(started[:19], "%Y-%m-%dT%H:%M:%S"))
    append({
        "kind": "pretrain-zorp", "name": run_dir.name, "status": "ok", "backfilled": True,
        "started": started, "finished": finished, "command": f"Zorp mlx_train.py --config {run_dir}/config.json",
        "config": json.loads((run_dir / "config.json").read_text()),
        "dataset": Path(summary and json.loads((run_dir / "config.json").read_text())["dataset_path"]).parent.name,
        "seed": None, "git": git_state(), "machine": machine(),
        "phases_seconds": {"train": round(os.path.getmtime(events) - t0, 1)},
        "wall_seconds": round(os.path.getmtime(events) - t0, 1), "metrics": summary,
        "memory_peak": {"footprint_mb": max((s["footprint_mb"] for s in samples), default=None),
                        "gpu_mb": max((s["gpu_mb"] for s in samples), default=None), "mps_driver_mb": None},
        "memory_note": (f"backfilled: macOS footprint sampled every 15 s by scamlens.tools.memsample from "
                        f"{samples[0]['ts']} ({len(samples)} samples); earlier peaks unmeasured; git state is at "
                        "backfill time, not launch time") if samples else "not measured",
    })
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pretrain")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--resume", help="'latest' or a step_N checkpoint directory; events and stderr are appended")
    p.add_argument("--no-check", action="store_true", help="skip scoring the last checkpoint after training")
    p.add_argument("--check-data", type=Path, default=DEFAULT_CHECK_DATA)
    c = sub.add_parser("check")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("--data", type=Path, default=DEFAULT_CHECK_DATA)
    c.add_argument("--tokenizer-dir", type=Path, default=(configured_root() / "pretrain/tokenizer-v0"))
    t = sub.add_parser("tokenizer")
    t.add_argument("--corpus", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--vocab", type=int, default=16384)
    t.add_argument("--keep-combining-marks", action="store_true")
    t.add_argument("--special-tokens", nargs="*", default=["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>",
                                                           "[DECIDE]", "<URL>", "<PHONE>", "<EMAIL>", "<ACCT>",
                                                           "<DATE>", "<NUM>"])
    b = sub.add_parser("backfill-pretrain")
    b.add_argument("run_dir", type=Path)
    b.add_argument("--started", required=True)
    b.add_argument("--pid", type=int, required=True)
    e = sub.add_parser("eval")
    e.add_argument("checkpoint", type=Path)
    e.add_argument("--data", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--tokenizer-dir", type=Path, default=(configured_root() / "pretrain/tokenizer-v0"))
    e.add_argument("--group-by", action="append", default=[])
    args = ap.parse_args(argv)
    if args.cmd == "eval":
        return evaluate(args.checkpoint, args.data, args.out, args.tokenizer_dir, args.group_by)
    if args.cmd == "pretrain":
        return pretrain(args.run_dir, args.resume, not args.no_check, args.check_data)
    if args.cmd == "check":
        return 2 if check(args.checkpoint, args.data, args.tokenizer_dir)["status"] == "regressed" else 0
    if args.cmd == "tokenizer":
        return tokenizer(args.corpus, args.out, args.vocab, args.keep_combining_marks, args.special_tokens)
    return backfill_pretrain(args.run_dir, args.started, args.pid)


if __name__ == "__main__":
    sys.exit(main())
