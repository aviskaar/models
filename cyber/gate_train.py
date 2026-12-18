"""Can this Mac train the base model? Run through cyber/gate_train.sh.

Passes when 50 LoRA steps finish with a finite loss under 60 GB of peak memory,
and the adapter they save is served by mlx_lm.server.
"""

import argparse
import json
import math
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

BASE = "mlx-community/Qwen4-35B-A3B-4bit-text"
FALLBACK = "Qwen/Qwen3.5-4B"
ITERS = 50
LIMIT_GB = 60.0


def make_rows(count, max_seq_length: int, n: int = 100) -> list[dict]:
    """Code-repair-shaped chats of several lengths, every fourth one near the limit.

    `count(messages)` is the rendered token count.
    """
    def chat(lines):
        body = "".join("  if (i%d < len) out[i%d] = src[i%d];\n" % (i, i, i) for i in range(lines))
        return [
            {"role": "user", "content": "Fix the heap overflow.\n```c\nvoid copy(char *out, const char *src, int len) {\n%s}\n```" % body},
            {"role": "assistant", "content": "```diff\n-  if (i0 < len) out[i0] = src[i0];\n+  if (i0 < len - 1) out[i0] = src[i0];\n```"},
        ]

    def fit(target):
        low, high = 0, 1
        while count(chat(high)) <= target:
            low, high = high, high * 2
        while high - low > 1:
            mid = (low + high) // 2
            low, high = (mid, high) if count(chat(mid)) <= target else (low, mid)
        return chat(low)

    sized = [fit(int(max_seq_length * share)) for share in (0.25, 0.5, 0.75, 0.97)]
    return [{"messages": sized[i % 4]} for i in range(n)]


def verdict(returncode: int, events: list[dict], iters: int, limit_gb: float):
    """(passed, peak GB, last loss, reason it failed)."""
    steps = [e for e in events if e["type"] == "step"]
    peak = max((e["memory_gb"] for e in steps), default=0.0)
    loss = steps[-1]["loss"] if steps else None
    errors = [e["message"] for e in events if e["type"] == "error"]
    dropped = sum(e.get("dropped_tokens", 0) for e in events if e["type"] == "init")
    if errors:
        why = errors[-1]
    elif returncode != 0:
        why = "exit %d (negative means killed, often for memory)" % returncode
    elif not steps or steps[-1]["step"] != iters:
        why = "did not reach step %d" % iters
    elif not math.isfinite(loss):
        why = "loss is not finite"
    elif peak >= limit_gb:
        why = "peak memory %.1f GB is not under %.0f GB" % (peak, limit_gb)
    elif dropped:
        why = "rows were dropped as too long"
    else:
        why = ""
    return not why, peak, loss, why


def train(args, base: str, max_seq_length: int):
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_tokenizer

    print("\n== %s at max_seq_length %d: downloading if needed" % (base, max_seq_length), flush=True)
    model_dir = snapshot_download(base)
    tokenizer = load_tokenizer(Path(model_dir))

    def count(messages):
        return len(tokenizer.apply_chat_template(messages, return_dict=False, enable_thinking=False))

    run = args.out / ("%s-%d" % (base.split("/")[-1], max_seq_length))
    run.mkdir(parents=True, exist_ok=True)
    data = run / "data.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in make_rows(count, max_seq_length)))
    config = run / "config.json"
    config.write_text(json.dumps({
        "run_dir": str(run), "method": "lora", "base_model": model_dir,
        "dataset_path": str(data), "learning_rate": 1e-5, "batch_size": 1,
        "iters": args.iters, "lora_layers": 8, "checkpoint_every_steps": args.iters,
        "max_seq_length": max_seq_length, "grad_checkpoint": True,
    }))
    events = []
    with open(run / "train.log", "w") as log:
        process = subprocess.Popen(
            [sys.executable, str(args.zorp / "zorp-train/python/mlx_finetune.py"),
             "--config", str(config)],
            stdout=subprocess.PIPE, stderr=log, text=True)
        for line in process.stdout:
            log.write(line)
            if line.startswith('{"'):
                events.append(json.loads(line))
                print(line.rstrip(), flush=True)
    return verdict(process.wait(), events, args.iters, LIMIT_GB), model_dir, run


def serves(model_dir: str, run: Path) -> str:
    """Empty if mlx_lm.server answers with the adapter loaded, else why not."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = "http://127.0.0.1:%d/v1/" % port
    with open(run / "server.log", "w") as log:
        server = subprocess.Popen(
            [sys.executable, "-m", "mlx_lm", "server", "--model", model_dir,
             "--adapter-path", str(run / "adapters"), "--port", str(port),
             "--chat-template-args", '{"enable_thinking":false}'],
            stdout=log, stderr=subprocess.STDOUT)
    try:
        body = json.dumps({"messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 8}).encode()
        request = urllib.request.Request(url + "chat/completions", body, {"Content-Type": "application/json"})
        for _ in range(120):
            if server.poll() is not None:
                return "server exited; see server.log"
            try:
                with urllib.request.urlopen(url + "models", timeout=5):
                    break
            except OSError:
                time.sleep(1)
        with urllib.request.urlopen(request, timeout=900) as response:
            return "" if json.load(response)["choices"] else "server returned no choices"
    except (OSError, KeyError, ValueError) as error:
        return "server did not answer: %s" % error
    finally:
        server.terminate()
        server.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zorp", type=Path, required=True, help="zorp checkout with the fixed trainer")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--iters", type=int, default=ITERS)
    args = parser.parse_args()

    attempts = [(args.base, 8192), (args.base, 4096)]
    if args.base == BASE:
        attempts.append((FALLBACK, 8192))
    lines = ["# Training gate, %s, %s" % (date.today(), platform.node()), "",
             "| Model | Max length | Result | Peak GB | Last loss | Why it failed |",
             "|---|---|---|---|---|---|"]
    passed = False
    for base, length in attempts:
        (passed, peak, loss, why), model_dir, run = train(args, base, length)
        if passed:
            why = serves(model_dir, run)
            passed = not why
        lines.append("| %s | %d | %s | %.1f | %s | %s |" % (
            base, length, "PASS" if passed else "FAIL", peak,
            "-" if loss is None else "%.3f" % loss, why.replace("\n", " ")[:300]))
        (args.out / "result.md").write_text("\n".join(lines) + "\n")
        if passed:
            break
    print("\n" + "\n".join(lines) + "\n\nSaved to %s" % (args.out / "result.md"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
