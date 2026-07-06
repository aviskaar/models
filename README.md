# Aviskaar

Aviskaar (आविष्कार, "invention"/"discovery") is a family of small, code-focused language models —
**Aviskaar-XXS / XS / S / M / L** (0.3B–6.4B total params) — that reimplement the full architectural
sophistication of a 230B-parameter frontier code model (Kimi-K2.7-Code: QLoRA-decomposed / Multi-Head
Latent attention, YaRN-scaled RoPE, sigmoid-routed sparse MoE with a shared expert) at a scale
trainable from scratch on a single rented GPU, a Mac with 48GB+ unified memory, or even a laptop CPU
for wiring checks.

Read `AVISKAAR-MODELS-BROCHURE.md` (or the PDF) for the full rationale — what this is, why it exists,
and where it's headed. `KIMI-K2.7-MINI-SPEC.md` documents the architecture in detail;
`KIMI-K2.7-MINI-COST-ESTIMATE.md` covers hardware requirements and training economics, including a
dedicated section on why long-context (128K/256K) training needs an attention-kernel change first,
not just a bigger GPU rental.

## Repo layout

```
pkg/llms_from_scratch/
  kimi_k27_mini.py         # Model: KimiK27MiniModel, MultiHeadLatentAttention, MoEFeedForward, ...
  tests/test_kimi_k27_mini.py
ch08_kimi_k27_mini/
  01_train_kimi_mini.py    # Single-node training script, checkpoint/resume support
  02_generate.py           # Load a checkpoint and sample from it
  data/fetch_corpus.py     # Fetch a real, filtered, permissively-licensed Python corpus
  TRAIN-AVISKAAR-XXS.md    # Verified step-by-step quickstart for the smallest preset
KIMI-K2.7-SPEC.md               # Full-scale Kimi K2.7 architecture reference
KIMI-K2.7-MINI-SPEC.md          # Aviskaar architecture spec (all 5 presets)
KIMI-K2.7-MINI-PLAN.md          # Implementation plan / phase tracking
KIMI-K2.7-MINI-COST-ESTIMATE.md # Hardware requirements, RunPod pricing, long-context findings
AVISKAAR-MODELS-BROCHURE.md     # Project rationale, vision, verified results
```

## Quickstart

```bash
python3.12 -m venv .venv   # torch has no 3.13/3.14 wheels yet as of writing
source .venv/bin/activate
pip install -r requirements.txt
```

Get a real training corpus:

```bash
cd ch08_kimi_k27_mini/data
python fetch_corpus.py --target-mb 100 --out aviskaar_python_corpus.txt
cd ..
```

Train Aviskaar-XXS (the smallest preset — full walkthrough in `TRAIN-AVISKAAR-XXS.md`):

```bash
mkdir -p checkpoints
PYTHONPATH=../pkg python 01_train_kimi_mini.py \
  --variant av_xxs \
  --data-path data/aviskaar_python_corpus.txt \
  --context-length 1024 \
  --batch-size 8 \
  --max-steps 1000 \
  --log-every 20 \
  --eval-every 100 \
  --eval-batches 5 \
  --save-every 100 \
  --save-path checkpoints/aviskaar_xxs.pt
```

Resume later with `--resume-from checkpoints/aviskaar_xxs.pt`; sample from a checkpoint with
`02_generate.py --checkpoint checkpoints/aviskaar_xxs.pt --prompt "def "`.

Run the test suite:

```bash
PYTHONPATH=pkg pytest pkg/llms_from_scratch/tests/test_kimi_k27_mini.py -v
```

## Presets

| Variant | Total params | Active params | Target hardware |
|---|---|---|---|
| Aviskaar-XXS | 0.29B | 0.11B | Any laptop CPU/GPU |
| Aviskaar-XS | 1.34B | 0.32B | Single 48-64GB unified-memory machine (Apple Silicon) |
| Aviskaar-S | 3.74B | 0.93B | Rented 24GB+ GPU (offloaded optimizer) or 80GB-class GPU |
| Aviskaar-M | 4.80B | 1.09B | Rented 80GB-class GPU |
| Aviskaar-L | 6.41B | 1.53B | Rented 80GB-class GPU |

## Autonomous training experiments

To let an agent iterate on hyperparameters/architecture autonomously (fixed time-budget training
runs, git-branch-per-experiment, keep/discard on `val_loss`), see `AUTORESEARCH.md` and the
`autoresearch` skill under `.claude/skills/`. Works for any preset (`av_xxs` through `av_l`).

## Note on data and checkpoints

Training corpora (`ch08_kimi_k27_mini/data/*.txt`) and model checkpoints
(`ch08_kimi_k27_mini/checkpoints/*.pt`) are `.gitignore`'d — corpora are multi-hundred-MB and fully
reproducible via `fetch_corpus.py`; checkpoints are multi-GB (weights + optimizer state) and exceed
GitHub's 100MB per-file limit. Regenerate both locally rather than expecting them in the repo.
