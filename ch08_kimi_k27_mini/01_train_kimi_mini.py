# Kimi K2.7 Mini (Aviskaar) — single-node pretraining script.
#
# Sized for the Aviskaar-S/M/L presets defined in
# pkg/llms_from_scratch/kimi_k27_mini.py (~4-7B total params, ~1-1.5B
# active). Unlike KIMI-K2.7-PLAN.md's full-scale training script (which
# assumes a multi-node cluster), this is meant to run on a single GPU or a
# single multi-GPU node. See docs/aviskaar/KIMI-K2.7-MINI-PLAN.md Phase 4 for design notes.
#
# By default this trains on the tiny "the-verdict" demo text used elsewhere
# in this repo (ch05) purely as an end-to-end smoke test of the
# architecture + training loop — swap in a real corpus via --data-path for
# an actual pretraining run.

import argparse
import math
import os
import time
from pathlib import Path

import requests
import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

from llms_from_scratch.kimi_k27_mini import (
    KIMI_K27_MINI_CONFIGS,
    KimiK27MiniModel,
    collect_aux_loss,
)


class TokenWindowDataset(Dataset):
    """Sliding-window next-token-prediction dataset (same scheme as ch02/ch05)."""

    def __init__(self, token_ids, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1:i + max_length + 1]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def load_demo_text(data_path):
    if data_path is not None:
        with open(data_path, "r", encoding="utf-8") as f:
            return f.read()

    file_path = "the-verdict.txt"
    url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"
    if not os.path.exists(file_path):
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(response.text)
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def build_dataloaders(text, tokenizer, context_length, batch_size, train_ratio=0.9):
    token_ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    split_idx = int(train_ratio * len(token_ids))

    train_ds = TokenWindowDataset(token_ids[:split_idx], max_length=context_length, stride=context_length)
    val_ds = TokenWindowDataset(token_ids[split_idx:], max_length=context_length, stride=context_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    return train_loader, val_loader


def cosine_lr_with_warmup(step, total_steps, warmup_steps, max_lr, min_lr_ratio=0.1):
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(progress, 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return max_lr * (min_lr_ratio + (1 - min_lr_ratio) * cosine)


def calc_loss_batch(input_batch, target_batch, model, device, aux_loss_weight=1.0):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    ce_loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target_batch.reshape(-1))

    aux_loss = collect_aux_loss(model)
    if aux_loss is not None:
        total_loss = ce_loss + aux_loss_weight * aux_loss
        return total_loss, ce_loss.item(), aux_loss.item()
    return ce_loss, ce_loss.item(), 0.0


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    model.eval()
    total, count = 0.0, 0
    for i, (inp, tgt) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        _, ce_loss, _ = calc_loss_batch(inp, tgt, model, device)
        total += ce_loss
        count += 1
    model.train()
    return total / max(count, 1)


def _default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(args):
    t_process_start = time.time()
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device else _default_device())

    cfg = dict(KIMI_K27_MINI_CONFIGS[args.variant])
    cfg["context_length"] = args.context_length
    # bf16 on MPS is still less mature than on CUDA; default to fp32 there unless explicitly requested.
    use_bf16 = args.bf16 and device.type in ("cuda", "mps")
    cfg["dtype"] = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = tiktoken.get_encoding("gpt2")
    cfg["vocab_size"] = tokenizer.n_vocab  # override mini-spec's 32k to match the demo tokenizer

    print(f"Variant: {args.variant} | context_length={cfg['context_length']} | dtype={cfg['dtype']} | device={device}")

    model = KimiK27MiniModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params / 1e9:.2f}B")

    text = load_demo_text(args.data_path)
    train_loader, val_loader = build_dataloaders(text, tokenizer, cfg["context_length"], args.batch_size)
    if len(train_loader) == 0:
        raise ValueError(
            "Training set produced 0 windows — the demo text is too short for this "
            "context_length/batch_size. Pass --data-path with a larger corpus, or "
            "reduce --context-length."
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.max_lr, betas=(args.beta1, args.beta2), weight_decay=args.weight_decay
    )

    total_steps = args.max_steps if args.max_steps else len(train_loader) * args.num_epochs
    warmup_steps = max(1, int(args.warmup_ratio * total_steps))

    global_step = 0
    tokens_seen = 0

    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = ckpt.get("global_step", 0)
        tokens_seen = ckpt.get("tokens_seen", 0)
        print(f"Resumed from {args.resume_from} at step {global_step} ({tokens_seen} tokens seen)")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    model.train()
    peak_mem_mb = 0.0  # running max for MPS, which has no built-in peak-memory counter like CUDA's

    epoch = 0
    while args.time_budget or epoch < args.num_epochs:
        for input_batch, target_batch in train_loader:
            if args.time_budget:
                elapsed = time.time() - t0
                lr = cosine_lr_with_warmup(elapsed, args.time_budget, args.warmup_ratio * args.time_budget, args.max_lr)
            else:
                lr = cosine_lr_with_warmup(global_step, total_steps, warmup_steps, args.max_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad()
            loss, ce_loss, aux_loss = calc_loss_batch(input_batch, target_batch, model, device, args.aux_loss_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_norm)
            optimizer.step()

            if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
                peak_mem_mb = max(peak_mem_mb, torch.mps.current_allocated_memory() / 1024 / 1024)

            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % args.log_every == 0:
                elapsed = time.time() - t0
                if args.time_budget:
                    pct = 100 * min(elapsed / args.time_budget, 1.0)
                    step_label = f"step {global_step:06d} ({pct:.1f}%)"
                else:
                    step_label = f"step {global_step:06d}/{total_steps}"
                print(
                    f"{step_label} | lr {lr:.2e} | "
                    f"ce_loss {ce_loss:.4f} | aux_loss {aux_loss:.6f} | "
                    f"tokens_seen {tokens_seen} | {elapsed:.1f}s"
                )

            if global_step % args.eval_every == 0:
                val_loss = evaluate(model, val_loader, device, max_batches=args.eval_batches)
                print(f"  -> val_loss {val_loss:.4f}")

            if args.save_path and args.save_every and global_step % args.save_every == 0:
                _save_checkpoint(args.save_path, model, optimizer, cfg, global_step, tokens_seen)
                print(f"  -> checkpoint saved at step {global_step}")

            if args.max_steps and global_step >= args.max_steps:
                break
            if args.time_budget and (time.time() - t0) >= args.time_budget:
                break
        epoch += 1
        if args.max_steps and global_step >= args.max_steps:
            break
        if args.time_budget and (time.time() - t0) >= args.time_budget:
            break

    if args.save_path:
        _save_checkpoint(args.save_path, model, optimizer, cfg, global_step, tokens_seen)
        print(f"Saved final checkpoint to {args.save_path}")

    # Grep-able summary block, consumed by the autoresearch experiment loop (see docs/AUTORESEARCH.md).
    final_val_loss = evaluate(model, val_loader, device)
    training_seconds = time.time() - t0
    total_seconds = time.time() - t_process_start
    if device.type == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    elif device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        peak_vram_mb = max(peak_mem_mb, torch.mps.current_allocated_memory() / 1024 / 1024)
    else:
        peak_vram_mb = None

    print("---")
    print(f"val_loss:         {final_val_loss:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {total_seconds:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}" if peak_vram_mb is not None else "peak_vram_mb:     n/a")
    print(f"total_tokens_M:   {tokens_seen / 1e6:.3f}")
    print(f"num_steps:        {global_step}")
    print(f"num_params_M:     {n_params / 1e6:.2f}")
    print(f"variant:          {args.variant}")

    return model


def _save_checkpoint(path, model, optimizer, cfg, global_step, tokens_seen):
    parent = os.path.dirname(path)
    if parent:
        Path(parent).mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg,
        "global_step": global_step,
        "tokens_seen": tokens_seen,
    }, path)


def parse_args():
    p = argparse.ArgumentParser(description="Train Kimi K2.7 Mini (Aviskaar-S/M/L)")
    p.add_argument("--variant", choices=list(KIMI_K27_MINI_CONFIGS), default="av_s")
    p.add_argument("--data-path", default=None, help="Path to a plaintext training corpus (default: the-verdict.txt demo)")
    p.add_argument("--context-length", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None, help="Stop after N optimizer steps (overrides num-epochs if set)")
    p.add_argument("--time-budget", type=float, default=None, help="Stop after N wall-clock seconds of training, cycling the dataset as needed (overrides --max-steps/--num-epochs). Used by the autoresearch workflow, see docs/AUTORESEARCH.md")
    p.add_argument("--max-lr", type=float, default=3e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.02)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--max-norm", type=float, default=1.0)
    p.add_argument("--aux-loss-weight", type=float, default=1.0, help="Scale on top of each MoE layer's aux_loss_alpha")
    p.add_argument("--bf16", action="store_true", help="Use bfloat16 (only takes effect on CUDA/MPS devices)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-batches", type=int, default=5)
    p.add_argument("--save-path", default=None, help="Where to write checkpoints (model + optimizer + step)")
    p.add_argument("--save-every", type=int, default=500, help="Save an intermediate checkpoint every N steps (0 to disable)")
    p.add_argument("--resume-from", default=None, help="Path to a checkpoint saved by this script; resumes model, optimizer, and step count")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
