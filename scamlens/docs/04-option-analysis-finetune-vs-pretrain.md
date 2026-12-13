# 04 · Fine-tune vs pretrain from scratch: option analysis and recommendation

## The goal, restated as a selection rule

> *"The smallest model with the highest accuracy"*, whether it comes from fine-tuning or
> pretraining, **and** a demonstration that Zorp RL Studio can do the whole pipeline end to end
> (tokenizer → pretraining → decision model → serving).

Those are two goals, and they can pull in different directions. To keep them honest, we fix the
**winner-selection rule before training anything**:

1. **Eligibility gates** (on the *real-only* test set, after calibration):
   - Scam-vs-legit macro-F1 ≥ **0.90** overall, and ≥ **0.85** on each of the English, Hindi and
     Hinglish slices.
   - False-positive rate on legitimate messages ≤ **3%** (accusing a real bank SMS of fraud is the
     costliest error for users' trust).
   - Noul ECE ≤ **0.05** after temperature scaling.
   - p95 latency ≤ **50 ms** for text on the M4 Pro (excluding OCR).
2. **Among eligible models, pick the smallest by total parameter count.** Ties within 1 point of
   F1 go to the smaller model.
3. If **no** model is eligible on Day 8, ship the best one, labelled "research preview", with the
   failed gates written in the model card.

*The thresholds are proposals. Confirm or change them (doc 08, D3). Without fixed thresholds,
"smallest with highest accuracy" can't be decided.*

## Option A: fine-tune a pretrained backbone

**What:** take **mmBERT-small** (~140M; ~48M with a Hindi-trimmed vocab, ~42M non-embedding) and
add our decision head (question embedding + Noul/Choice/Score outputs). Train on BharatScamBench.
Compare against Laya-multilingual (322M) zero-shot and fine-tuned.

| | |
|---|---|
| **Expected accuracy** | High. The backbone has seen ~3T tokens across 1,800 languages, including Hindi and romanised text. |
| **Mac cost** | Small: 14K examples × ~5 epochs on a 50M encoder is **minutes to an hour per run**. Dozens of runs are feasible. |
| **Risk** | Low. Main risks: the trimmed vocab may hurt Hinglish (check), and licence checks. |
| **Zorp story** | Partial. Zorp has `mlx_finetune.py`, but it's LoRA through `mlx-lm` on *decoder chat models*. An encoder + decision-head fine-tune is new Zorp work (doc 05). |
| **Size floor** | ~48M (vocab-trimmed), maybe ~30M with layer dropping/distillation later. |

## Option B: pretrain from scratch with Zorp

**What:** use Zorp RL Studio end to end: assemble a multilingual corpus → **train our own BPE
tokenizer** (`train_bpe.py`) → **pretrain** a small Qwen-style model (`mlx_train.py`) → add the
decision head → fine-tune on BharatScamBench → calibrate → serve.

### What the Mac can actually do (compute budget)

Training compute ≈ **6 × N × D** FLOPs (N = parameters, including the output head; D = tokens).
The M4 Pro GPU's sustained throughput in MLX bf16 for small models is an assumption until we
measure it on Day 3; planning figure: **~3 TFLOPS effective** (roughly 35–40% of peak).

| Model (N incl. head) | Tokens (D) | FLOPs | Mac time @ 3 TFLOPS | Verdict |
|---|---|---|---|---|
| 20M | 0.5B | 6.0e16 | ~6 h | Easy; a good first sanity run |
| **40M** | **1.0B** | 2.4e17 | **~22 h** | **Target for the 10-day plan** |
| 60M | 1.5B | 5.4e17 | ~50 h | Possible if Day 3 throughput beats the estimate |
| 100M | 2.0B | 1.2e18 | ~4.6 days | Doesn't fit alongside everything else |
| 250M (Zorp default recipe) | 5B | 7.5e18 | ~29 days | No |

Memory is not the constraint; time is. A 40M model trains comfortably within the 26 GB budget (spec
§9.3). Short sequences help a lot: SMS-length inputs need only **256-token context**, so attention
cost is negligible.

**Reality check:** ~1B tokens is about 20–25 tokens per parameter, roughly "Chinchilla-optimal" for
40M parameters, but **~3,000× less data than mmBERT saw**. The model will learn the scam domain
well, and general language, rare phrasings and Hindi grammar poorly.

### Corpus for pretraining (~1B tokens)

| Share | Source (licences to verify) | Why |
|---|---|---|
| ~40% | English web text (e.g. FineWeb-Edu sample) | General English |
| ~35% | Hindi (e.g. AI4Bharat Sangraha / IndicCorp v2, FineWeb-2 Hindi) | Devanagari Hindi |
| ~15% | Romanised Hindi / Hinglish (e.g. L3Cube HingCorpus, transliterated Hindi) | How people actually text |
| ~10% | In-domain: SMS/notification-style text, bank/telecom/government notices, scam awareness pages, unlabelled scam-dataset text **excluding test-split messages** | Domain adaptation, which is where a small model can win |

### Tokenizer

Train a **byte-level BPE** in Zorp on a balanced sample of the corpus above. Recommended vocab
**16,384**. A small vocab keeps the embedding share low, which matters at 40M. Add the special
tokens from doc 03's structured prefix (`[MODALITY=…]`, `[APP=…]`, `<PHONE>`, `<UPI>`, `<URL>`…).
Report **characters per token per script** (Zorp's token inspector already computes compression):
Devanagari shouldn't be more than ~2× worse than English. GPT-2's tokenizer is roughly 5–8× worse.

| | |
|---|---|
| **Expected accuracy** | Medium. Likely fine on in-distribution English scams; weaker on Hindi, unseen campaigns and adversarial rewording. |
| **Mac cost** | One ~1-day pretraining run, plus the same fine-tune cost as A. |
| **Risk** | Medium-high. Only one real shot at the full pretrain in 10 days; a bug found late costs a day. |
| **Zorp story** | **Complete**: it's the end-to-end demo. |
| **Size floor** | Whatever we pick: 20–40M is feasible. |

## Head-to-head

| Criterion | A: fine-tune mmBERT-small | B: pretrain in Zorp |
|---|---|---|
| Accuracy (expected) | **Higher** | Lower, especially on Hindi/Hinglish and unseen campaigns |
| Calibration | Similar after temperature scaling | Similar after temperature scaling |
| Smallest *eligible* size | ~48M, likely eligible | 20–40M, eligibility uncertain |
| Time to first result | Day 3 | Day 6 |
| Proves Zorp can pretrain + tokenize end to end | No | **Yes** |
| Owns tokenizer, data lineage and weights fully | Partly (inherits mmBERT's data) | **Yes** |
| Research contribution | Decision framing vs plain classifier | Same + "how small can a domain-pretrained decision model be" |

## Recommendation

**Run both, in parallel, with one shared data, evaluation and serving stack, and let the fixed
selection rule pick the shipped model.**

- **Track A (fine-tune) is the safety net and accuracy ceiling.** It produces a shippable model by
  ~Day 5 no matter what. It also sets the bar Track B is measured against.
- **Track B (Zorp from scratch) is the headline.** It shows Zorp RL Studio doing tokenizer →
  pretrain → decision model → serve. Size it at **~40M** so the pretrain fits in about a day of Mac
  time, with a 20M sanity run first.
- **Honest expectation:** Track A probably wins on accuracy, and Track B may win on size if it
  clears the gates. Either outcome is a result. "A 40M model pretrained from scratch on a Mac mini
  reaches X% of a 3T-token encoder's accuracy" is a publishable finding either way, *as long as we
  don't decide the conclusion before measuring.*
- **If you can only pick one:** pick **A** for "ready to serve in 10 days", **B** for "prove Zorp".
  You said pretraining is what you want. My advice is still to keep A running. It's cheap, and
  without it there's no way to say whether B is good.

### Track B architecture choice: causal decoder, decision head on the last token

Zorp's `mlx_train.py` already pretrains a **causal** (next-token) Qwen-style model. Encoders
(BERT-style, bidirectional) are usually better at classification for their size, but building an
MLM pretraining loop in Zorp is extra work we may not have time for. Plan:

1. Pretrain causal, exactly as Zorp does today (smallest change to Zorp).
2. For the decision fine-tune, append a `[DECIDE]` token and read its final hidden state into the
   decision head. That's the same pattern as JEV-27B's decision block on a decoder backbone.
3. **Experiment (cheap):** during fine-tuning, also try **removing the causal mask** so the model
   becomes bidirectional. Causal-pretrained models adapted this way often improve on
   classification.
4. MLM pretraining in Zorp is a v2 option, not a 10-day item.

### What we skip in 10 days (spec phases)

- **Phase 4 (preference optimisation) and Phase 5 (RL): descoped.** Zorp's `mlx_finetune.py` doesn't
  run DPO today (it refuses if `mlx-lm` lacks a preference trainer), and the spec itself says RL
  needs a stable supervised baseline and a reliable eval first. 10 days gets us to a calibrated
  supervised model. Preference/RL is the next milestone.
- **Free-text questions.** v1 uses a **fixed question registry** (≈25 questions; doc 06). With
  ~14K examples, the model can't learn to answer arbitrary new questions reliably, and a fixed
  registry also avoids the wording-sensitivity failures seen in Jev/Laya.

## Possible Track C (only if time remains): distil A into a smaller B

Use the Track A model's calibrated probabilities as soft targets to fine-tune a 20M Track B model.
This often closes much of the gap. **But** it's a model-authored label, which Zorp's ADR 0063/0143
rules forbid for its feedback loop. Decide whether that rule applies to offline distillation before
doing it (doc 08, D6).
