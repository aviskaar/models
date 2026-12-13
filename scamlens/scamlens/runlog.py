"""Run ledger: one record per training, evaluation or data session, for the research paper.

    with RunLog("finetune", "ndm-e1-seed0", config=vars(args), dataset="bsb-v1", seed=0) as log:
        with log.phase("train"):
            ...
        log.set(train_rows=len(train), tokens=..., device="mps")
        with log.phase("eval"):
            ...
    report["run"] = log.record

Each record is appended to <data root>/runs/ledger.jsonl and holds: what ran
(kind, name, command line, config, seed, dataset version), the code (git
commit and dirty state of the models and zorp repos), the machine (chip,
memory, macOS) and software versions, wall time per phase and in total,
throughput figures the script sets, and peak memory.

Memory is sampled in a background thread: the process footprint and its GPU
share from macOS `footprint` (GPU memory is unified memory on Apple Silicon
and is not in RSS), plus the PyTorch MPS driver allocation when torch is in
use. A value that was not measured is recorded as null with a reason, never
left out.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from scamlens.paths import runs_dir

REPOS = {"models": Path(__file__).resolve().parents[2], "zorp": Path(__file__).resolve().parents[3] / "zorp"}
PACKAGES = ["torch", "transformers", "tokenizers", "mlx", "datasets", "scikit-learn", "numpy", "anthropic"]


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def git_state() -> dict:
    out = {}
    for name, path in REPOS.items():
        commit = _run(["git", "rev-parse", "HEAD"], path)
        status = _run(["git", "status", "--porcelain"], path) if commit else ""
        # A commit alone does not pin uncommitted code, so hash the diff and the untracked files'
        # names and contents: two runs with the same hash ran the same code.
        diff = _run(["git", "diff", "HEAD"], path) if status else ""
        untracked = _run(["git", "ls-files", "--others", "--exclude-standard"], path) if status else ""
        h = hashlib.sha256(diff.encode())
        for f in sorted(untracked.splitlines()):
            fp = path / f
            if fp.is_file() and fp.stat().st_size < 5_000_000:
                h.update(f.encode()); h.update(fp.read_bytes())
        out[name] = {"commit": commit or None, "branch": _run(["git", "branch", "--show-current"], path) or None,
                     "dirty": bool(status) if commit else None,
                     "uncommitted_sha256": h.hexdigest()[:16] if status else None}
    return out


def machine() -> dict:
    mem = _run(["sysctl", "-n", "hw.memsize"])
    return {
        "chip": _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
        "cpu_cores": os.cpu_count(),
        "memory_gb": round(int(mem) / 2**30) if mem.isdigit() else None,
        "os": f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0] else platform.platform(),
        "python": platform.python_version(),
        "packages": {p: _version(p) for p in PACKAGES if _version(p)},
    }


def _version(package: str) -> str | None:
    try:
        return md.version(package)
    except md.PackageNotFoundError:
        return None


class _MemorySampler(threading.Thread):
    def __init__(self, every: float = 5.0):
        super().__init__(daemon=True)
        self.every = every
        self.peak = {"footprint_mb": None, "gpu_mb": None, "mps_driver_mb": None}
        self.pids = {os.getpid()}
        self._stop = threading.Event()

    def _bump(self, key, value):
        if value is not None and (self.peak[key] is None or value > self.peak[key]):
            self.peak[key] = round(value, 1)

    def sample(self):
        from scamlens.tools.memsample import footprint

        # This process plus any child doing the work (a Zorp training run), summed at each sample.
        fps = [fp for fp in (footprint(pid) for pid in list(self.pids)) if fp]
        if fps:
            self._bump("footprint_mb", sum(fp["footprint_mb"] for fp in fps))
            self._bump("gpu_mb", sum(fp["gpu_mb"] for fp in fps))
        torch = sys.modules.get("torch")
        if torch is not None and torch.backends.mps.is_available():
            self._bump("mps_driver_mb", torch.mps.driver_allocated_memory() / 2**20)

    def run(self):
        while not self._stop.wait(self.every):
            self.sample()

    def stop(self):
        self._stop.set()
        self.sample()


class RunLog:
    def __init__(self, kind: str, name: str, config: dict | None = None, dataset: str | None = None,
                 seed: int | None = None, sample_every: float = 5.0):
        self.record = {
            "kind": kind, "name": name, "status": "running",
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "finished": None,
            "command": " ".join(sys.argv), "config": _jsonable(config or {}), "dataset": dataset, "seed": seed,
            "git": git_state(), "machine": machine(),
            "phases_seconds": {}, "wall_seconds": None, "metrics": {},
            "memory_peak": None,
            "memory_note": "macOS footprint (total and GPU share) and torch MPS driver allocation, sampled "
                           f"every {sample_every:g}s; null means not measured",
        }
        self._t0 = time.perf_counter()
        self._sampler = _MemorySampler(sample_every)

    def _others(self) -> list[str]:
        """Other training processes running now. Shared GPU time changes wall time, so it is recorded."""
        from scamlens.tools.memsample import processes

        mine = self._sampler.pids
        return sorted({cmd[:160] for pid, cmd in processes() if pid not in mine})

    def __enter__(self):
        self._concurrent = set(self._others())
        self._sampler.start()
        return self

    def mark(self, name: str | None):
        """Start phase `name`, ending the current one; None just ends it. For linear scripts."""
        now = time.perf_counter()
        if getattr(self, "_current", None):
            cur, t = self._current
            self.record["phases_seconds"][cur] = round(self.record["phases_seconds"].get(cur, 0) + now - t, 2)
        self._current = (name, now) if name else None

    @contextmanager
    def phase(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.record["phases_seconds"][name] = round(
                self.record["phases_seconds"].get(name, 0) + time.perf_counter() - t, 2)

    def watch(self, pid: int) -> None:
        """Include a child process in the memory samples (its footprint is added to ours)."""
        self._sampler.pids.add(pid)

    def ref(self) -> dict:
        """Where the finished record will be: reports store this, not the record, because a
        report is written before the run (and its memory and wall time) is over."""
        return {"ledger": str(runs_dir() / "ledger.jsonl"), "kind": self.record["kind"],
                "name": self.record["name"], "started": self.record["started"]}

    def set(self, **metrics):
        self.record["metrics"].update(_jsonable(metrics))

    def __exit__(self, exc_type, exc, tb):
        self.mark(None)
        self._sampler.stop()
        self.record["concurrent_runs"] = sorted(self._concurrent | set(self._others()))
        self.record["memory_peak"] = self._sampler.peak
        self.record["wall_seconds"] = round(time.perf_counter() - self._t0, 2)
        self.record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.record["status"] = "ok" if exc_type is None else f"failed: {exc_type.__name__}: {exc}"
        append(self.record)
        return False


def append(record: dict) -> None:
    with (runs_dir() / "ledger.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str))
