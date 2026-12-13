# 08 · Decisions needed before the final design document

Each has a recommendation. Answer "agree" or change it; these feed `10-final-design.md` on Day 1.

| # | Decision | Recommendation | Why |
|---|---|---|---|
| **D1** | Run both tracks, or only one? | **Both**: Track A (fine-tune mmBERT-small) as safety net, Track B (Zorp from scratch, ~40M) as headline | Doc 04. A guarantees a shippable model; B proves Zorp. You can't tell if B is good without A. |
| **D2** | Multimodal approach for v1 | **OCR front-end + text decision model (M1)**; VLM/vision encoder is v2 | Doc 03. No labelled screenshot corpus exists for native vision; M1 reuses all text data. |
| **D3** | Winner-selection thresholds | F1 ≥ 0.90 overall, ≥ 0.85 per language; FPR on legit ≤ 3%; ECE ≤ 0.05; p95 ≤ 50 ms; then smallest wins | Doc 04. "Smallest with highest accuracy" needs fixed numbers to be decidable. |
| **D4** | Track A inside Zorp or outside first? | **Outside first** (PyTorch/HF on MPS, fastest path), **port the decision head into Zorp** (`mlx_decide.py`) for Track B and the final serve | Doc 05 G2. Avoids blocking A on Zorp engineering. |
| **D5** | Question format | **Fixed registry of ~25 questions** (doc 06 §3); free-text questions later | Small data can't support free-text generalisation; avoids wording sensitivity. |
| **D6** *(revised)* | Model-authored labels vs Zorp's rule | Synthetic data: label set in code, never in test. **Claude Fable pre-labels the 500 real messages** (decided). Unreviewed Fable labels allowed **in training only**, tagged `fable_unreviewed`; **test labels always human-sourced**; results reported with and without unreviewed labels. No distillation in v1 | Doc 09 §4. Needs your confirmation that this fits Zorp's ADR 0063/0143. |
| **D7** | Languages for v1 | English, Hindi (Devanagari), **Hinglish (romanised)** as three separately reported slices | Hinglish is how most Indian SMS/WhatsApp scams are written; Laya collapsed on Hindi, so slice reporting is mandatory. |
| **D8** | Where ScamLens lives | **A new repo `aviskaar/scamlens`**; these docs move there. General decision-model pieces go into `aviskaar/zorp` | You said it's a separate thing. I can't create repos from this session; please create it (empty is fine) and I'll move the docs. |
| **D9** *(decided)* | Real-data labelling | **Fable pre-labels; you and your partner review half each in a shared artifact** (decided). Proposed additions: second-model (Opus 5.5) disagreement routing, all test rows reviewed, 10% blind audit, 50-row overlap for agreement | Doc 09. Self-reported LLM confidence alone misses confident mistakes. |
| **D10** | Teacher models (JEV-27B, larger LLMs) | Not used for labels in v1; can be run as an **extra baseline** in the eval report if time allows | D6 + size. |
| **D12** *(decided)* | Licensing | **Track B (pretrained from scratch) released under MIT, free for commercial use; Track A (fine-tuned) not.** Consequence: Track B trains only on MIT/Apache/CC0/CC BY data (attribution in model card); no OpenRAIL, NC or unlicensed sources | Doc 06b. Check generator terms for synthetic data and Anthropic's terms for Fable pre-labels. |
| **D11** | Phases 4–5 (preference, RL) | **Descoped from the 10 days**; next milestone after a stable calibrated baseline | Spec §6 itself makes RL conditional; Zorp's DPO path isn't available in its current `mlx-lm`. |

## Questions only you can answer

1. ~~Who annotates?~~ **Answered:** Claude Fable pre-labels; you and your partner review half each
   (doc 09). Still open: OK with the routing additions in doc 09 §2 (second model, blind test
   and audit rows, 50 overlap rows)?
2. **Which "Laya" and Ollama models did you have in mind?** I found Convai Innovations' Laya
   (English 421M; multilingual 322M on mmBERT-base) and AutoTrust's JEV-9B/27B/35B (also on
   Ollama). If you meant different ones, tell me.
3. **Is a Rust app (ScamLens Bharat) part of Day 10**, or is "ready to serve" = Zorp loopback
   `/v1/decide` plus a simple demo page?
4. ~~Commercial use?~~ **Answered (D12):** Track B is MIT, free for commercial use; Track A isn't
   released that way.
