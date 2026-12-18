# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Two projects: Aviskaar (below) and ScamLens System One (`scamlens/`, its own README and tests;
run `pytest` from `scamlens/` with `SCAMLENS_DATA_ROOT` set for anything that touches data).

Aviskaar is a from-scratch PyTorch reimplementation of the Kimi-K2.7-Code architecture (QLoRA-decomposed
/ Multi-Head Latent attention, YaRN-scaled RoPE, sigmoid-routed sparse MoE with a shared expert), scaled
down to five trainable presets (`av_xxs` through `av_l`, 0.3B-6.4B total params). The full rationale,
architecture spec, cost/hardware analysis, and verified training results live in the markdown/PDF docs
under `docs/aviskaar/` — read `docs/aviskaar/AVISKAAR-MODELS-BROCHURE.md` and `docs/aviskaar/KIMI-K2.7-MINI-SPEC.md` before making
architectural changes.

## On-device export (`pkg/zorp_arch`)

`pkg/zorp_arch` is the PyTorch reference of the Qwen-style decoder and mean-pool classifier that
ScamLens uses (parameter names match `scamlens_mlx.py`, so MLX safetensors load with
`strict=True`), plus ONNX export and `python -m zorp_arch.package`, which builds an unsigned
candidate package and refuses to write a manifest if the ONNX graph drifts from the reference.
Training stays in MLX. Signing, verification and the apps live in `aviskaar/zorp`
(`zorp-model-pkg`, `zorp-runtime`, `zorp-core`) and `aviskaar/zorp-apps`; the design is ADR 0155 in
`aviskaar/zorp`. Run `PYTHONPATH=pkg pytest pkg/zorp_arch/tests`. `scamlens/golden/golden_v1.json`
is the label-independent parity set; its SHA-256 goes in every manifest.

## Commands

```bash
# Setup (torch has no Python 3.13/3.14 wheels yet — use 3.12)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the test suite
PYTHONPATH=pkg pytest pkg/llms_from_scratch/tests/test_kimi_k27_mini.py -v

# Run a single test
PYTHONPATH=pkg pytest pkg/llms_from_scratch/tests/test_kimi_k27_mini.py::test_moe_no_expert_starvation_over_large_batch -v

# Fetch a real training corpus (permissively-licensed, deduplicated Python)
cd ch08_kimi_k27_mini/data && python fetch_corpus.py --target-mb 100 --out corpus.txt

# Train (see ch08_kimi_k27_mini/TRAIN-AVISKAAR-XXS.md and TRAIN-ON-64GB-MAC.md for full walkthroughs)
cd ch08_kimi_k27_mini
PYTHONPATH=../pkg python 01_train_kimi_mini.py --variant av_xxs --data-path data/corpus.txt \
  --context-length 1024 --batch-size 8 --max-steps 1000 --save-path checkpoints/model.pt

# Resume from a checkpoint
PYTHONPATH=../pkg python 01_train_kimi_mini.py --variant av_xxs --data-path data/corpus.txt \
  --resume-from checkpoints/model.pt --save-path checkpoints/model.pt --max-steps 2000

# Sample from a trained checkpoint
PYTHONPATH=../pkg python 02_generate.py --checkpoint checkpoints/model.pt --prompt "def "
```

There is no build step, linter, or CI config in this repo — the test suite above is the only
verification step to run before committing changes to `kimi_k27_mini.py`.

## Architecture

Everything lives in **`pkg/llms_from_scratch/kimi_k27_mini.py`** — a single self-contained file (no
dependency on Hugging Face `transformers`, no other files in this package). Key pieces, in the order
a forward pass touches them:

- **`KIMI_K27_MINI_CONFIGS`** — a dict of five preset configs (`av_xxs`, `av_xs`, `av_s`, `av_m`,
  `av_l`), each just a plain dict of hyperparameters. `av_m`/`av_l`/`av_xs`/`av_xxs` are all derived
  from `av_s`'s config via dict-spread + overrides — check `av_s` first when tracing a config value
  that isn't obviously overridden in a smaller preset (e.g. `qk_nope_head_dim`/`qk_rope_head_dim`/
  `v_head_dim` are identical across all five presets, inherited unchanged from `av_s`).
- **`KimiK27MiniModel`** — root module: embedding → `TransformerBlock` stack → final norm → output head.
- **`TransformerBlock`** — the first `first_k_dense_replace` layers use a dense `FeedForward` (SwiGLU);
  every layer after that uses `MoEFeedForward` instead. This mirrors the real Kimi-K2.7 pattern of a
  dense-layer prefix before the MoE layers begin.
- **`MultiHeadLatentAttention`** — the QLoRA-decomposed attention (a.k.a. Multi-Head Latent Attention
  in the DeepSeekV3/Kimi lineage). Queries are down-projected to `q_lora_rank` then up-projected per
  head; keys/values share a single down-projected latent (`kv_lora_rank`) that's up-projected per head,
  with a separate small RoPE-only slice (`qk_rope_head_dim`) shared across all heads rather than
  up-projected. **This computes the full `[seq_len, seq_len]` attention score matrix directly** (no
  FlashAttention-style fused kernel) — memory scales O(seq_len²), which is the reason long-context
  (128K+) training isn't currently feasible on a single GPU. See `docs/aviskaar/KIMI-K2.7-MINI-COST-ESTIMATE.md` §7
  before changing context lengths significantly; the fix path is swapping in
  `torch.nn.functional.scaled_dot_product_attention`, not yet done.
- **`MoEFeedForward`** — sigmoid-scored (not softmax) top-k expert routing with `norm_topk_prob` and a
  `routed_scaling_factor`, plus an always-on `shared_expert`. Tracks a Switch-Transformer-style
  load-balancing auxiliary loss on every forward pass, stored on `self.last_aux_loss` rather than
  returned — **not** part of the module's return value, so callers must read it back explicitly.
  `collect_aux_loss(model)` sums this across all MoE layers after a forward pass; the training script
  adds it to the loss before `.backward()`. **This loops over experts in Python** (not batched/
  vectorized), which is the main throughput bottleneck, especially on MPS where per-op dispatch
  overhead is high — a known, documented limitation, not an oversight.
- **`compute_rope_params`/`apply_rope`** — YaRN-style RoPE frequency scaling (same wavelength-threshold
  smoothing formula used in this project's sibling `llama3.py`, not something Aviskaar-specific).
  Buffers are registered with `persistent=False`, so **RoPE cos/sin are recomputed fresh at model
  init from the current config, not restored from a checkpoint** — this means `--context-length` can
  differ between a training run and a later `--resume-from` of the same checkpoint without issue.

### Training script (`ch08_kimi_k27_mini/01_train_kimi_mini.py`)

Single-node/single-GPU (or MPS/CPU) training loop — no distributed/multi-node support, unlike the
full-scale Kimi K2.7 plan documented in `KIMI-K2.7-PLAN.md`. Auto-detects CUDA → MPS → CPU. Checkpoints
save model weights + optimizer state + step/token counters together; `_save_checkpoint` creates missing
parent directories automatically. The tokenizer is currently GPT-2's (via `tiktoken`) used as a
placeholder — it overrides each preset's own `vocab_size` (32,000) with the tokenizer's real vocab size
at startup, so a loaded checkpoint's actual embedding size may not match the value in
`KIMI_K27_MINI_CONFIGS`. Also supports `--time-budget <seconds>`, which overrides
`--max-steps`/`--num-epochs` and cycles the dataset until the wall-clock budget is hit, printing a
grep-able `val_loss`/`peak_vram_mb`/etc. summary block at the end — this is what
`docs/AUTORESEARCH.md`'s autonomous experiment loop (also runnable as the `autoresearch` skill under
`.claude/skills/`) drives to compare experiments on equal footing regardless of what changed.
`ch08_kimi_k27_mini/rigor.py` adds noise-aware (bootstrap significance) keep/discard on top of that,
since single MPS/CPU runs aren't bit-for-bit reproducible even with the seed pinned.

### Data (`ch08_kimi_k27_mini/data/fetch_corpus.py`)

Streams `codeparrot/codeparrot-clean-valid` (not the gated `bigcode/the-stack-smol` referenced in the
brochure as the aspirational source — that one requires interactive Hugging Face auth). Filters to
permissive licenses (MIT/Apache-2.0/BSD-2/3-clause/ISC), drops autogenerated files, dedupes by content
hash. Corpora and checkpoints are `.gitignore`'d (multi-hundred-MB and multi-GB respectively) —
regenerate locally rather than expecting them to be present after a fresh clone.
