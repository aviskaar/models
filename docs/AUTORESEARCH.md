# autoresearch (Aviskaar, any preset)

This is [karpathy's autoresearch](https://github.com/karpathy/autoresearch) idea applied to this
repo's own architecture: give an agent a small but real training setup and let it experiment
autonomously, on a fixed time budget, keeping changes that lower the loss and discarding ones that
don't. Unlike upstream autoresearch (a generic nanochat-style GPT, CUDA/Hopper-only), this trains
**Aviskaar** — this repo's from-scratch Kimi-K2.7-mini reimplementation — at whichever preset
(`av_xxs` through `av_l`) fits the hardware at hand: Apple Silicon (MPS), CPU, or CUDA. See
[trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx) for a sibling
MLX port that independently confirmed the fixed-budget-loop pattern works well on Apple Silicon,
including a warning about run-to-run noise (see "Noise and rigor" below) — the source of this
repo's `rigor.py`.

This document is the full protocol. For a quick invocable entry point, see
`.claude/skills/autoresearch/SKILL.md`.

## 0. Pick a preset and hardware-appropriate defaults

| Variant | Total / active params | Target hardware | Known-good `--context-length`/`--batch-size` |
|---|---|---|---|
| `av_xxs` | 0.29B / 0.11B | Any laptop CPU/GPU | `1024`/`8` (smoke-tested), `2048`/`16` on a 64GB Apple Silicon machine |
| `av_xs` | 1.34B / 0.32B | Single 48–64GB unified-memory machine (Apple Silicon) | `2048`/`4` or `1024`/`16` — see `ch08_kimi_k27_mini/TRAIN-ON-64GB-MAC.md` |
| `av_s` | 3.74B / 0.93B | Rented 24GB+ GPU (offloaded optimizer) or 80GB-class GPU | Not yet exercised end-to-end — start conservative, see `aviskaar/KIMI-K2.7-MINI-COST-ESTIMATE.md` |
| `av_m` | 4.80B / 1.09B | Rented 80GB-class GPU | Same as above |
| `av_l` | 6.41B / 1.53B | Rented 80GB-class GPU | Same as above |

Detect the machine before picking numbers off this table: `torch.cuda.is_available()` /
`torch.backends.mps.is_available()` for device, and available RAM/VRAM for how much headroom there
is. `av_s`/`av_m`/`av_l` have no verified batch/context combination yet in this repo — treat the
first run at those sizes as calibration (start small, watch for OOM, grow from there), not a known
value to copy.

The attention implementation is **O(seq_len²) in memory** (no fused kernel yet — see
`aviskaar/KIMI-K2.7-MINI-COST-ESTIMATE.md` §7), so context length and batch size trade off against each other
rather than scaling independently. `TRAIN-ON-64GB-MAC.md` has a worked memory table for `av_xs` at
several context/batch combinations if you need a concrete reference for the tradeoff math.

## Setup

Work with the user to:

1. **Agree on a run tag**: propose one from today's date plus the variant, e.g. `xxs-mar5`. The
   branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current `main`.
3. **Read the in-scope files**:
   - `README.md`, `CLAUDE.md` — repo context.
   - `aviskaar/KIMI-K2.7-MINI-SPEC.md` — architecture rationale for the five presets.
   - `ch08_kimi_k27_mini/01_train_kimi_mini.py` — training loop, optimizer, hyperparameters. **You edit this.**
   - `pkg/llms_from_scratch/kimi_k27_mini.py` — model architecture, including the `KIMI_K27_MINI_CONFIG_*` dict for your chosen variant. **You edit this too.**
4. **Verify a real corpus exists**: check `ch08_kimi_k27_mini/data/*.txt`. If missing, tell the human
   to run (see `TRAIN-AVISKAAR-XXS.md`/`TRAIN-ON-64GB-MAC.md` for sizing guidance):
   ```bash
   cd ch08_kimi_k27_mini/data && python fetch_corpus.py --target-mb 15 --out aviskaar_corpus.txt
   ```
5. **Initialize a results ledger**: create `results-<variant>.tsv` with just the header row (see
   format below). Different presets aren't comparable to each other, so each variant gets its own
   file — don't share one `results.tsv` across variants. The baseline gets recorded after the first
   run.
6. **Point `rigor.py` at this session**: edit `TRAIN_CMD` at the top of `ch08_kimi_k27_mini/rigor.py`
   to match the chosen variant, corpus path, context-length/batch-size, and time budget.
7. **Confirm and go.**

## Experimentation

Each experiment runs on a single machine for a **fixed time budget** — default **300s (5 minutes)**,
via `--time-budget`. Pick a value once per session and don't change it mid-sweep; comparisons across
experiments only mean something if the clock is held constant. `--time-budget` overrides
`--max-steps`/`--num-epochs` and cycles the dataset for as long as needed to fill the budget.

Launch an experiment like this (fill in your chosen variant and the numbers from the table above):

```bash
cd ch08_kimi_k27_mini
PYTHONPATH=../pkg python 01_train_kimi_mini.py \
  --variant av_xxs \
  --data-path data/aviskaar_corpus.txt \
  --context-length 2048 \
  --batch-size 16 \
  --time-budget 300 \
  --log-every 20 \
  --eval-every 100 \
  --eval-batches 5 \
  > run.log 2>&1
```

**What you CAN do:**
- Edit `01_train_kimi_mini.py` — optimizer, LR schedule, batch size, loss weighting, training loop.
- Edit the chosen variant's `KIMI_K27_MINI_CONFIG_*` dict in `kimi_k27_mini.py` — depth, `emb_dim`,
  head counts, LoRA ranks, expert count/size, RoPE scaling, etc. You can also edit the shared modules
  (`MultiHeadLatentAttention`, `MoEFeedForward`, `FeedForward`, `RMSNorm`) if an idea calls for it —
  just keep changes scoped to what your variant actually uses; the other four presets share this file.

**What you CANNOT do:**
- Modify `ch08_kimi_k27_mini/data/fetch_corpus.py` or swap tokenizers mid-sweep — the corpus and
  tokenizer must stay fixed so `val_loss` stays comparable across runs in the same session.
- Change what `evaluate()` / `calc_loss_batch()` compute in `01_train_kimi_mini.py` — cross-entropy
  `val_loss` (plus the MoE aux loss added pre-backward) is the fixed metric here, standing in for
  upstream autoresearch's `val_bpb`.
- Install new dependencies beyond what's already in `requirements.txt`.
- Change variant mid-sweep. If you want to explore a different preset, that's a new run tag/branch
  and a new results ledger, not a continuation of the current one.

**Simplicity criterion**: same as upstream. A small `val_loss` win that adds a pile of hacky
complexity isn't worth it. A simplification with equal or better `val_loss` is a clear win.

**The first run** always establishes the baseline — run `01_train_kimi_mini.py` as-is before changing
anything.

## Output format

The script prints a grep-able summary block at the end of every run:

```
---
val_loss:         2.103400
training_seconds: 300.1
total_seconds:    312.4
peak_vram_mb:     3120.4
total_tokens_M:   9.830
num_steps:        38
num_params_M:     320.15
variant:          av_xxs
```

Pull it out of the log with:

```bash
grep "^val_loss:\|^peak_vram_mb:" run.log
```

`peak_vram_mb` is a true peak on CUDA, a running-max sample on MPS (no native peak counter there),
and `n/a` on CPU.

## Noise and rigor

On MPS/CPU there's no bit-for-bit determinism guarantee across identical reruns (kernel-level
nondeterminism even with the seed pinned), so re-running the *exact same* `01_train_kimi_mini.py` can
move `val_loss` on its own — this is exactly the experience documented in
[autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx)'s README and `rigor.py`.

`ch08_kimi_k27_mini/rigor.py` is a working port of that tool for this repo's `val_loss` metric:

```bash
cd ch08_kimi_k27_mini
python rigor.py run "halve the batch size"            # 3 seeds vs current best, 95% confidence
python rigor.py run "widen dense FFN" --seeds 5 --confidence 0.9
python rigor.py best                                   # show current best
python rigor.py log                                    # show every scored config
```

It bootstraps `P(candidate mean < best mean)` from a few reruns instead of trusting one noisy delta,
records every hash of `01_train_kimi_mini.py` it has already scored (so identical proposals are never
re-run), and writes to a variant-scoped `rigor_ledger-<variant>.jsonl` — it never edits the training
script, touches git, or changes `evaluate()`. Practical rule if you're doing the loop below by hand
instead: obvious wins/losses (a large delta) don't need a second look; a marginal delta that would
flip your keep/discard call does — either rerun once more, or reach for `rigor.py`.

## Logging results

Log every experiment to `results-<variant>.tsv` (tab-separated — commas break in descriptions).
Columns:

```
commit	val_loss	peak_mem_gb	status	description
```

1. git commit hash (short, 7 chars)
2. `val_loss` achieved (e.g. `2.103400`) — use `0.000000` for crashes
3. peak memory in GB, `.1f` (peak_vram_mb / 1024) — use `n/a` if unavailable, `0.0` for crashes
4. status: `keep`, `discard`, or `crash`
5. short description of what this experiment tried

```
commit	val_loss	peak_mem_gb	status	description
a1b2c3d	2.312000	3.0	keep	baseline
b2c3d4e	2.201500	3.0	keep	increase max-lr to 6e-4
c3d4e5f	2.350000	3.0	discard	swap ReLU^2 for SiLU in dense FFN
d4e5f6g	0.000000	n/a	crash	widen emb_dim without adjusting head_dim (shape mismatch)
```

`results-<variant>.tsv` (and `rigor_ledger-<variant>.jsonl`) stay untracked by git — do not commit
them.

## The experiment loop

LOOP FOREVER (on branch `autoresearch/<tag>`):

1. Check git state — current branch/commit.
2. Tune `01_train_kimi_mini.py` and/or the variant's config in `kimi_k27_mini.py` with an
   experimental idea.
3. `git commit` the change.
4. Run the experiment (`> run.log 2>&1`, never `tee` — don't flood context) — or use `rigor.py run
   "<description>"` for a significance-gated decision instead of a single run.
5. `grep "^val_loss:\|^peak_vram_mb:" run.log`.
6. Empty grep output means a crash — `tail -n 50 run.log` for the traceback. Fix it if it's a dumb
   mistake (shape mismatch, typo); otherwise log `crash` and move on. If shapes are involved, running
   `PYTHONPATH=../pkg pytest pkg/llms_from_scratch/tests/test_kimi_k27_mini.py -v` first can save a
   full experiment's worth of wall-clock time.
7. Log the result to `results-<variant>.tsv`.
8. `val_loss` improved (lower) → advance the branch, keep the commit.
9. `val_loss` equal or worse → `git reset` back to where you started.

**Timeout**: each experiment should take roughly `--time-budget` seconds plus a few seconds of
overhead. If a run runs more than 2x over, kill it and treat it as a failure.

**NEVER STOP**: once the loop starts, don't pause to ask whether to continue. The human may be away
and expects autonomous progress until manually interrupted. If out of ideas: re-read
`aviskaar/KIMI-K2.7-MINI-SPEC.md` and `aviskaar/KIMI-K2.7-MINI-COST-ESTIMATE.md` for angles, try combining previous
near-misses, or attempt more structural changes (routing, LoRA ranks, dense/MoE layer split).
