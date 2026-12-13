---
name: autoresearch
description: >
  Autonomous, fixed-time-budget training-experiment loop for any Aviskaar
  preset (av_xxs through av_l) using this repo's own from-scratch
  Kimi-K2.7-mini architecture (pkg/llms_from_scratch/kimi_k27_mini.py) and
  training script (ch08_kimi_k27_mini/01_train_kimi_mini.py). Adapted from
  Karpathy's autoresearch and the autoresearch-mlx Apple Silicon port: spins up
  a dedicated git branch, repeatedly edits the training script and/or model
  config, runs a fixed wall-clock-budget training run, reads back val_loss,
  keeps the change if it wins or reverts if it doesn't, and logs every
  experiment to a variant-scoped results ledger — indefinitely, without
  stopping to ask permission. Use when the user says "autoresearch", "run
  autoresearch", "train av_xxs" / "train av_xs" / "train Aviskaar-S/M/L", "run
  an autonomous training experiment loop", "let it train itself overnight", or
  asks to kick off self-directed hyperparameter/architecture search on any
  Aviskaar model size.
---

# Autoresearch: Aviskaar (any preset)

Full protocol lives in `docs/AUTORESEARCH.md` — read it in full before starting. This
file is the quick entry point plus the parts that differ by which preset you're training.

## 1. Pick the variant

Ask (or infer from context) which preset to train: `av_xxs`, `av_xs`, `av_s`, `av_m`, or `av_l`. Then
detect the machine (`torch.cuda.is_available()`, `torch.backends.mps.is_available()`, available
RAM/VRAM) and cross-reference `docs/AUTORESEARCH.md`'s variant/hardware table:

| Variant | Scale | Fits on |
|---|---|---|
| `av_xxs` | 0.29B total | any laptop CPU/GPU |
| `av_xs` | 1.34B total | single 48-64GB unified-memory machine (Apple Silicon) |
| `av_s` | 3.74B total | rented 24GB+ GPU (offload) or 80GB-class GPU |
| `av_m` / `av_l` | 4.8B / 6.4B total | rented 80GB-class GPU |

If the requested variant doesn't fit the detected hardware, say so before starting rather than
launching a run that will OOM.

## 2. Run the setup steps in `docs/AUTORESEARCH.md`

Branch (`autoresearch/<variant>-<tag>`), read the in-scope files, verify/fetch a real corpus
(`ch08_kimi_k27_mini/data/fetch_corpus.py`), create `results-<variant>.tsv`, and point
`ch08_kimi_k27_mini/rigor.py`'s `TRAIN_CMD` at this session's variant/corpus/context-length/batch-size.

## 3. Run the fixed-time-budget experiment loop

Loop forever per `docs/AUTORESEARCH.md`'s "The experiment loop" section: edit
`01_train_kimi_mini.py` and/or the variant's `KIMI_K27_MINI_CONFIG_*` dict in
`pkg/llms_from_scratch/kimi_k27_mini.py`, commit, run with `--time-budget` (or `rigor.py run
"<description>"` for a significance-gated decision instead of eyeballing one run), grep the
`val_loss`/`peak_vram_mb` summary block out of the log, record it, keep or revert. Never stop to ask
"should I keep going?" — that's explicit in the protocol doc.

## Where things live

- `ch08_kimi_k27_mini/01_train_kimi_mini.py` — the file you tune (training loop/optimizer/hyperparams).
- `pkg/llms_from_scratch/kimi_k27_mini.py` — the file you tune (model architecture/config).
- `ch08_kimi_k27_mini/rigor.py` — noise-aware keep/discard (bootstrap significance testing).
- `docs/AUTORESEARCH.md` — the full protocol: setup, CAN/CANNOT-edit rules, output format, results.tsv
  columns, noise caveats, the loop itself.
- `docs/aviskaar/KIMI-K2.7-MINI-SPEC.md` / `docs/aviskaar/KIMI-K2.7-MINI-COST-ESTIMATE.md` — architecture and hardware/cost
  background, useful when you run out of ideas mid-loop.
