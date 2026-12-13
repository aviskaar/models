# 02 · Baselines landscape

*What already exists and what we can start from. Researched 2026-11-29. Vendor numbers are
vendor-reported unless marked otherwise. Verify licences and parameter counts on each model card
before use; several figures below come from mirrors or secondary sources.*

## A. Decision models (the "System One" family)

| Model | Who | Size | Backbone | Licence | Multilingual / Hindi | Notes |
|---|---|---|---|---|---|---|
| **Jev** (1.13) | TypeSafe AI | closed | closed | API only | English-centric | The original. Defines Noul/Choice/Score. Reference point, not something we can train from. |
| **Laya** (English) | Convai Innovations | ~421M | ModernBERT-large + decision head trained from scratch | Apache-2.0 | English | 0.766 on a 2,000-decision typed benchmark (vendor). Audits: shipped confidence uncalibrated; order-sensitive; **0/10 on Hindi intents** (60 labels). |
| **Laya-multilingual** | Convai Innovations | ~322M | **mmBERT-base** | Apache-2.0 (per family page; confirm on the card) | 100+ languages incl. Hindi | **The most relevant starting point.** 1,024-token default context. Check derived checkpoints' licences: some fine-tunes are CC BY-NC. |
| **JEV-9B / JEV-27B / 35B (Ollama)** | AutoTrust AI | 9B–35B | Frozen Qwen + ~109M decision block | Apache-2.0 | English-centric training data | Distilled from Jev 1.13. Far too large for the target and for the Mac at training time. Useful as a **teacher / labeller**, and its "frozen backbone + small decision block" recipe is the pattern for Track A. |

> I couldn't find an Ollama model that's a decision model in the Jev sense apart from AutoTrust's
> JEV-35B on the Ollama library. If you have specific Ollama models in mind, add them here.

## B. Small multilingual encoders (backbones for S1-A / Track A)

| Model | Size | Notes |
|---|---|---|
| **mmBERT-small** (JHU CLSP) | ~140M total, **~42M non-embedding** | ModernBERT architecture, 22 layers, hidden 384, 8,192 context, 256K vocab, 1,800+ languages incl. Hindi. Most of its size is the vocabulary. |
| **mmBERT-small-hin (trimmed vocab)** (alphaedge-ai) | **~48.5M** (16K vocab) | mmBERT-small with vocab trimmed to Hindi. **Check that it still covers English and romanised Hinglish**: the trimming may drop Latin-script tokens we need. A 32K-vocab variant exists. |
| **mmBERT-base** | ~300M | Laya-multilingual's backbone. |
| MuRIL, IndicBERT v2 (Google / AI4Bharat) | ~110–280M | Older Indian-language encoders trained on transliterated text too; worth a single comparison run. |
| hindi-modernbert (kkkamur07) | ~188M | Hindi-only from-scratch ModernBERT; Hindi-only is a poor fit for Hinglish/English. |

**Why mmBERT-small matters for the "smallest model" goal:** with a trimmed vocabulary it's ~50M
parameters, already inside the spec's S1-C range (50M–300M), and it was pretrained on ~3T tokens. A
from-scratch model on the Mac sees maybe 1–2B tokens (doc 04).

## C. Screenshot / OCR models (for the multimodal path, doc 03)

| Model | Size | Notes |
|---|---|---|
| **indic-ocr-mlx** (MLX port of bodhan-ai/indic-ocr) | not stated | English + 22 Indian languages; runs on Apple Silicon via MLX. Lead candidate; test on real screenshots. |
| OvisOCR2 (MLX 4-bit) | ~0.8B variant | Compact general OCR VLM; unclear Devanagari quality. |
| Tesseract (`hin`+`eng`) | tiny | Classic baseline; weak on stylised UI fonts but free and fast. |
| Apple Vision framework text recognition | OS built-in | On-device and fast. **Whether it supports Devanagari on macOS 27 needs checking.** |
| Small VLMs (SmolVLM, small Qwen-VL / Gemma variants) via `mlx-vlm` | 0.5–3B | End-to-end image → answer. A stretch comparison only (doc 03). |

## D. Public data we can bootstrap from (doc 06 for the full plan)

| Dataset | Size | Notes |
|---|---|---|
| Shade63/scam-classification-multiclass (HF) | ~14K | Indian-context SMS/email, multi-class (financial fraud, bank phishing, govt impersonation…). Check language mix, licence and label quality. |
| bolewara/hinglish-scam-text-dataset (HF) | 3,787 | Mostly UCI SMS Spam (English); **only ~63 Hinglish rows**, hand-written. |
| haxrits/ScamShield-IN (HF) | ? | Indian scam messages with analyses. |
| Spam SMS in Hindi (IEEE DataPort) | 3,894 | Spam/ham only, so it's coarse. |
| ICFD-31k (IJCAI 2026) | 31K transcripts | Conversational fraud (calls). Availability unclear; relevant to the transcript modality later. |

**There's no large public Hinglish UPI-phishing SMS corpus.** That gap is real, and it's why
synthetic data plus a small set of reviewed real examples is the plan.

## What this means for the plan

1. **The S1-A baseline is mmBERT-small** (fine-tuned classifier). It's cheap and strong, and it's
   the bar for everything else.
2. **Laya-multilingual zero-shot** is a free "off-the-shelf decision model" baseline: run it before
   training anything, to show what we'd get for nothing (expect weak Hindi and bad calibration).
3. **Track A (fine-tune) uses mmBERT-small, trimmed vocab where possible, plus our own decision
   head.** We don't need Laya's head: ours is trained on our question registry.
4. **JEV-27B is a possible teacher, not a candidate.** But Zorp's rule against model-authored labels
   (doc 05, §4) has to be resolved before any model labels anything.

## References

- Thoughtworks — Evaluating decision models for document categorization: https://www.thoughtworks.com/insights/blog/generative-ai/evaluating-decision-models-for-document-categorization
- Laya as a Typed Probabilistic Assessor (calibration reproduction): https://arxiv.org/pdf/2609.33843
- Do System One Decisions Add Up? Probabilistic coherence: https://arxiv.org/pdf/2609.33971
- Confidence Is Not a Promise — audit of typed decision models: https://arxiv.org/pdf/2610.36311
- Maya a1 — order sensitivity in a non-autoregressive decision model: https://arxiv.org/pdf/2611.09803
- Fast Models, Slow Evidence — System-1 decision models for agent harnesses: https://arxiv.org/pdf/2610.02267
- Jeva: System One Models from First Principles: https://arxiv.org/pdf/2610.18773
- JevOut: Natural Context Can Flip Decision Models: https://arxiv.org/pdf/2609.30243
- Typed Decision Models: Early Evidence Audit and Checklist: https://arxiv.org/pdf/2609.32160
- Ordinal-Scale Bias in JEV-like models: https://arxiv.org/pdf/2609.38827
- Laya (Convai Innovations): https://huggingface.co/convaiinnovations/laya
- JEV-27B (AutoTrust AI): https://huggingface.co/autotrust/JEV-27B
- mmBERT-small: https://huggingface.co/jhu-clsp/mmBERT-small · paper https://arxiv.org/abs/2509.06888
- mmBERT-small-hin-16384: https://huggingface.co/alphaedge-ai/mmBERT-small-hin-16384
- indic-ocr-mlx: https://huggingface.co/HashNuke/indic-ocr-mlx
- Shade63 scam multiclass: https://huggingface.co/datasets/Shade63/scam-classification-multiclass
- bolewara Hinglish scam text: https://huggingface.co/bolewara/hinglish-scam-text-dataset
- ScamShield-IN: https://huggingface.co/datasets/haxrits/ScamShield-IN
- Spam SMS in Hindi: https://ieee-dataport.org/documents/spam-sms-hindi-language
