# 03 · Multimodal design: text and screenshots

## Requirement

People test scam detectors by **pasting text or dropping a screenshot** (SMS app, WhatsApp chat,
email, payment-request page). ScamLens v1 must accept both and return the same structured decision.

## Three ways to do it

| Option | How | Pros | Cons | 10-day fit |
|---|---|---|---|---|
| **M1. OCR front-end + text decision model** | Screenshot → OCR → normalised text + layout/UI features → the same decision model as text | One model to train; reuses all text data; the OCR swaps independently; easy to debug (you can see the OCR text) | OCR errors propagate; loses purely visual cues (fake logos, QR codes) unless extracted as features | **Yes, recommended for v1** |
| M2. Vision encoder fused into the decision model | Small image encoder (e.g. SigLIP-class) → projected tokens → decision backbone | "Truly" multimodal; can learn visual cues | Needs paired image training data we don't have (thousands of labelled screenshots); harder to train on the Mac in 10 days | No, v2 |
| M3. Small VLM end-to-end (0.5–3B via `mlx-vlm`) | Fine-tune a VLM to answer the typed questions | Strong out-of-the-box image understanding | 10–50× larger than our target; slow; not "smallest model"; probabilities from generated tokens need extra calibration work | Comparison only, if time allows |

**Recommendation: M1 for v1.** It's honest to call v1 "multimodal at the system level": image in,
decision out, through a documented OCR stage. The spec already says OCR is preprocessing, not a
learned capability of the first checkpoint (§3.2). M2 is the natural v2 once real screenshot data
exists.

## M1 pipeline

```
screenshot (PNG/JPG)
   │
   ├─► [1] Image hygiene: strip EXIF/location metadata, downscale, never store the original by default
   │
   ├─► [2] OCR (pluggable): indic-ocr-mlx | Apple Vision | Tesseract hin+eng
   │        → text lines with bounding boxes + per-line confidence
   │
   ├─► [3] Layout & UI parsing (rules, no ML in v1):
   │        - Which app? (SMS / WhatsApp / email / browser), from UI chrome heuristics
   │        - Sender line: phone number vs DLT header (e.g. "VM-HDFCBK", "AD-AMAZON")  ← strong signal
   │        - Message bubbles vs UI text (drop timestamps, battery, buttons)
   │        - URLs and UPI IDs (regex), QR-code presence (detector), phone numbers
   │
   ├─► [4] Normalisation (shared with the text path):
   │        Unicode NFC, Devanagari normalisation, URL → domain + flags, PII masking
   │        (numbers → <PHONE>, UPI handles → <UPI>, keeping the bank suffix like "@okhdfc")
   │
   └─► [5] Decision-model input:
            [MODALITY=screenshot][APP=sms][SENDER=dlt:VM-HDFCBK][OCR_CONF=0.82] <message text>
```

The text path runs steps 4–5 only, with `[MODALITY=text]`.

### Why the structured prefix matters

The **DLT sender header** is one of the strongest legitimacy signals for Indian SMS. Since TRAI's DLT
rules, genuine bank and business SMS come from registered alphanumeric headers, while scams often
arrive from 10-digit mobile numbers or lookalike headers. URL domain features (lookalike domains,
link shorteners, `.apk` links) are similar. Feeding these as explicit tokens lets a small model use
them without having to learn them from raw pixels. **But** it can also teach a shortcut ("phone
number = scam"), so the evaluation set must include legitimate messages from phone numbers and
scams from header-like senders (doc 06, adversarial slice).

### OCR uncertainty feeds abstention

Low mean OCR confidence is passed in as a feature and **also** used by the abstention policy: if the
OCR is bad, the model should be more willing to say "insufficient evidence". It also gets a separate
response code, `ocr_unreliable`, so the app can ask for pasted text instead.

## OCR selection (Day 2 experiment)

Collect **~50 real screenshots** (English, Hindi, Hinglish; SMS + WhatsApp; light and dark mode) and
measure, per engine:

- Character error rate (CER) against hand transcription, by script
- Latency on the M4 Pro
- Whether bubbles and senders are kept separate

Pick the engine with the best Devanagari CER under ~500 ms. The decision model doesn't depend on
which engine wins.

## Training data for screenshots

- **Render synthetic screenshots** from text examples using SMS/WhatsApp-style HTML templates (light
  and dark, Android and iOS chrome, varied fonts) → OCR them → train on the *OCR output*. The model
  then learns from realistic OCR noise. Rendering is cheap and labels carry over from the source
  text.
- **Real screenshots** (consented, PII-redacted) go primarily into the **test set**, so the
  screenshot accuracy we report is on real images, not our own renders.

## Output additions for screenshots

The §8 output contract gains:

```json
"input": {
  "modality": "screenshot",
  "ocr_engine": "indic-ocr-mlx@<version>",
  "ocr_mean_confidence": 0.82,
  "extracted_text_hash": "sha256:…"
}
```

The extracted text itself is returned to the app only when needed for display, and it isn't logged
by default (privacy principle 8).

## Out of scope for v1

Voice notes/call audio (needs ASR; the transcript modality can come later), native image
understanding (M2), video, and QR-code *decoding* (we detect presence only).
