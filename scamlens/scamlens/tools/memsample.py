"""Sample the memory of every running training process, for the paper's compute record.

    python -m scamlens.tools.memsample [--every 15]

Every N seconds, for each process whose command line names a training script
(Zorp's mlx_train.py or a scamlens module), records macOS `footprint`: the
process's total footprint and its GPU share (IOAccelerator). On Apple Silicon
GPU memory is unified memory, and RSS does not include it, which is why
footprint is used. Appends JSON lines to <data root>/runs/memory-samples.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time

from scamlens.paths import runs_dir

WATCH = re.compile(r"mlx_train\.py|scamlens\.(ndm|baselines|pretrain|data)")
_SIZE = re.compile(r"([\d.]+)\s*(B|KB|MB|GB)")
_UNIT = {"B": 1 / 2**20, "KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}


def _mb(text: str) -> float | None:
    m = _SIZE.search(text)
    return float(m.group(1)) * _UNIT[m.group(2)] if m else None


def footprint(pid: int) -> dict | None:
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    total = next((_mb(line.split("Footprint:")[1]) for line in out.splitlines() if "Footprint:" in line), None)
    if total is None:
        return None
    gpu = sum(_mb(line) or 0 for line in out.splitlines() if "IOAccelerator" in line)
    return {"footprint_mb": round(total, 1), "gpu_mb": round(gpu, 1)}


def processes() -> list[tuple[int, str]]:
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    me = os.getpid()
    found = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        exe = os.path.basename(cmd.split(" ", 1)[0])
        if int(pid) != me and exe.startswith("python") and WATCH.search(cmd) and "memsample" not in cmd:
            found.append((int(pid), cmd))
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--every", type=float, default=15.0)
    args = ap.parse_args(argv)
    path = runs_dir() / "memory-samples.jsonl"
    while True:
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        with path.open("a") as f:
            for pid, cmd in processes():
                fp = footprint(pid)
                if fp:
                    f.write(json.dumps({"ts": now, "pid": pid, "command": cmd[:300], **fp}) + "\n")
        time.sleep(args.every)


if __name__ == "__main__":
    raise SystemExit(main())
