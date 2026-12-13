# 05 · Zorp RL Studio: what exists and what ScamLens needs from it

*Based on reading `aviskaar/zorp` at commit `27ba670` (2026-11-29): `zorp-train/`, the RL Studio spec
(`docs/superpowers/specs/2026-10-27-rl-studio-design.md`), the pretraining design
(`…/2026-09-14-zorp-developer-mode-pretraining-design.md`), and ADRs 0133 and 0143. No code changes
proposed yet; this lists the work.*

## 1. What Zorp RL Studio already does

| Stage | Zorp component | Status |
|---|---|---|
| Datasets | `.jsonl` with a `text` field; dataset manifests under `~/.zorp/training/datasets/` | Exists |
| Tokenizer | `zorp-train/python/train_bpe.py`: byte-level BPE via HF `tokenizers`, vocab 8K–64K, special tokens; token inspector with chars/token | Exists |
| Architecture | YAML recipes (`zorp-dense-250m`: Qwen-style, GQA, QK-norm, tied embeddings); analytic parameter calculator (`recipe.rs`) | Exists |
| Pretraining | `mlx_train.py`: causal LM on Apple Metal via MLX, bf16, AdamW + cosine, grad accumulation, JSONL events, safetensors checkpoints; reports `"data": "real"\|"synthetic"` (ADR 0133) | Exists |
| Fine-tuning | `mlx_finetune.py`: LoRA/SFT through `mlx-lm` on a base model; **DPO refuses to run** if `mlx-lm` lacks a preference trainer | Exists (decoder chat models only) |
| Registry + serving | `registry.rs` + `mlx_serve.py`: serves a checkpoint on loopback with an **OpenAI-compatible chat/completions API** | Exists (text generation only) |
| Feedback loop | Work log of thumbs/edits → SFT + preference datasets (ADR 0143) | Exists (chat answers only) |

That means **tokenizer training and causal pretraining, the core of "Zorp can pretrain end to end",
already exist.** Track B (doc 04) is mostly a matter of using them on our corpus.

## 2. What's missing for ScamLens

| # | Gap | Needed for | Size | Notes |
|---|---|---|---|---|
| G1 | **Decision-head training** (`mlx_decide.py`): question embeddings + Noul/Choice/Score heads on a backbone; multi-task loss (spec §6) | A and B | **L** | The central new piece. Same JSONL event protocol as `mlx_train.py`, so the UI and supervisor reuse works. |
| G2 | **Encoder backbone support** (load mmBERT-small into MLX, or run Track A in PyTorch-MPS outside Zorp) | A | M | Decision in doc 08 (D4). Running A outside Zorp first is faster; porting is cleaner for the story. |
| G3 | **Bidirectional fine-tune option** (drop the causal mask in fine-tuning) | B experiment | S | One flag in the model's `__call__`. |
| G4 | **Calibration step** (temperature per primitive, fitted on validation; saved as `calibration.json` next to the checkpoint) | A and B | S | |
| G5 | **Decision serving endpoint**: `POST /v1/decide` returning the spec §8 schema, alongside or instead of chat completions | A and B | M | Must validate the output schema server-side. "Ready to serve" depends on this. |
| G6 | **Evaluation harness**: accuracy, macro-F1, log loss, Brier, ECE, reliability diagrams, selective risk, per-slice (language × category × modality), latency p50/p95 | A and B | M | Shared by both tracks; produces the numbers for the selection rule. |
| G7 | **Screenshot preprocessing** (OCR + layout parsing, doc 03) in front of `/v1/decide` | A and B | M | Lives in the ScamLens runtime, not in `zorp-train`. |
| G8 | **Recipe for a ~20–40M model at 256 context** with 16K vocab | B | XS | A new YAML recipe; the parameter calculator already handles it. |
| G9 | **Corpus builder** for the multilingual mix (doc 04), deduplicated against the test set | B | M | Mostly data scripts. Zorp just takes the resulting `.jsonl`. |
| G10 | **Decision-model feedback in RL Studio**: thumbs up/down on a *decision*, "correct label" instead of "better answer" | Later (Phase 4–5) | M | Not in 10 days, but it's how RL Studio's loop extends to ScamLens. |

## 3. Proposed placement

```
aviskaar/zorp                         ScamLens project (separate repo, see README)
─────────────                         ───────────────────────────────────────────
zorp-train/python/
  train_bpe.py        (exists)  ◄──── tokenizer for Track B
  mlx_train.py        (exists)  ◄──── pretraining for Track B
  mlx_decide.py       (NEW, G1/G3/G4)  general "decision head" trainer: not ScamLens-specific
  mlx_serve.py        (+ /v1/decide, G5)
recipes/zorp-dense-40m-256.yaml (NEW, G8)
                                      benchmark/      BharatScamBench data + schema
                                      questions/      question registry (doc 06)
                                      runtime/        OCR, normalisation, PII masking (G7)
                                      eval/           evaluation harness (G6)
                                      corpus/         pretraining corpus builder (G9)
```

The principle: **anything general goes in Zorp** (decision heads, calibration, a decide endpoint are
useful for any decision model), and **anything scam-specific stays in ScamLens.** That matches the
spec's "ScamLens must remain independent of the underlying model runtime" (§10).

## 4. Conflicts with Zorp's existing rules (need a decision)

Zorp's ADRs are strict, and some ScamLens plans touch them:

1. **ADR 0063 / 0143: "the feedback signal is the person's or code's, never the model grading
   itself."** ScamLens plans to (a) generate **synthetic examples with an LLM** and (b) possibly
   **distil** from a teacher model. Proposed reading:
   - Synthetic generation is fine **if the label comes from the generation spec** (we ask for "a
     Hinglish KYC-suspension scam" and the label is set by us in code, not read back from the
     model), and every synthetic row is marked `provenance: synthetic` and **excluded from test
     sets**.
   - LLM-as-labeller and distillation soft labels are **model-authored labels**. Under Zorp's rules
     they're not allowed unless a human reviews them. Default: don't use them in v1.
2. **ADR 0133: "a run trains on a real corpus or says it did not."** This fits us well. Every run
   reports its dataset, example counts and synthetic/real split in its `init` event.
3. **"No model starts a run, trains, or serves a checkpoint."** Unaffected. All runs are started by
   a person in RL Studio.

## 5. What "Zorp did it end to end" will mean, concretely

The demo is credible if a reviewer can see, inside RL Studio:

1. The corpus manifest (sources, token counts, real/synthetic split).
2. The tokenizer trained in Zorp, with chars/token per script.
3. The pretraining run: loss curve, throughput, memory, **what it trained on**.
4. The decision fine-tune run on BharatScamBench, with the same reporting.
5. The calibration report and evaluation report against Track A.
6. The checkpoint served from the registry, answering `/v1/decide` for a pasted SMS and a
   screenshot.
