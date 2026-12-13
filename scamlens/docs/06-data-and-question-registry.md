# 06 · Data plan (BharatScamBench v0) and question registry

## 1. Sources and how each is used

> The public datasets are surveyed and profiled in **doc 06b**. Short version: ~8,200 real
> India-linked scam SMS (IMC 2025, CC BY 4.0) exist; real Hindi/Hinglish scams and real legitimate
> Indian transactional messages don't, so the 500-message collection should target those.

| Source | Est. volume | Train | Val | Test | Notes |
|---|---|---|---|---|---|
| **Public datasets** (doc 02 §D) after licence + quality filtering | 5–15K | ✓ | ✓ | ✗ by default | Labels remapped to our taxonomy; noisy. Used in test only if a human re-reviews the rows. |
| **Synthetic, LLM-generated from specs** | 6–10K | ✓ | ✓ | **✗ never** | Label set in code from the generation spec (doc 05 §4). Marked `provenance: synthetic`. |
| **Synthetic screenshots** (rendered from text rows, doc 03) | = text rows sampled | ✓ | ✓ | ✗ | Labels carry over. |
| **Real, Fable-pre-labelled + human-reviewed** (pilot) | **500** | ✓ | ✓ | **✓ primary** | Collected with consent, PII-redacted. Pre-labelled by Claude Fable; every test row and all uncertain rows are human-reviewed (doc 09). |
| **Real screenshots** | 100–200 (inside the 500) | ✗ | some | ✓ | The only honest measure of screenshot performance. |
| **Unseen-campaign test set** | 100+ | ✗ | ✗ | ✓ separate | Scam *templates* deliberately absent from train/val (e.g. hold out all "electricity bill disconnection" and "FedEx customs" scams). |
| **Adversarial slice** | 100+ | ✗ | ✗ | ✓ separate | Legit SMS from 10-digit numbers; scams with DLT-like headers; scams padded with benign text; keyword-free scams; legit bank SMS full of "urgent/blocked/OTP" words. |

**Reported headline numbers come from real data with human-sourced labels only** (`label_source` ≠ `fable_unreviewed`; see doc 09). Synthetic data can make a
model look much better than it is if it leaks into evaluation.

### Where the 500 real examples come from

The hardest part of the 10 days, since it depends on people, not compute. Candidate sources, in
order of ease:
1. The team's own phones (opt-in): export scam and legitimate SMS/WhatsApp messages, including
   legit bank/OTP/delivery messages, which matter just as much.
2. Friends/family collection drive with a simple consent note.
3. Public scam-awareness posts (government advisories, bank warnings, news) quoting real scam text.
   Check terms of use.
4. Re-reviewed public dataset rows (counted as real only after human review).

**Aim for ~50% legitimate.** A scam detector evaluated only on scams can't measure its false-positive
rate.

### Synthetic generation recipe

- **Generation grid:** category (taxonomy §7.1) × language {en, hi-Deva, hi-Latn/Hinglish} ×
  channel {SMS, WhatsApp, email} × sender type {DLT header, 10-digit number, lookalike header,
  unknown} × manipulation tactic {urgency, authority, reward, fear, secrecy, none} ×
  legit/scam/ambiguous.
- **Legit twins:** for each scam template, generate legitimate messages about the same topic (a
  real KYC reminder, a real courier update, a real OTP) so the model can't win on topic words
  alone.
- **Diversity controls:** dedup by MinHash, cap examples per template, vary length, typos,
  code-mixing ratio.
- **Template IDs** recorded on every row, so splits keep a template in one split only (spec §7.3).
- **Spot-check:** a person reviews a random 5% of synthetic rows for label correctness. If more
  than 10% are mislabelled, fix the generator and regenerate. Don't patch individual rows.

### Privacy (principle 8)

- Mask before storage: phone numbers → `<PHONE>`, UPI handles → `<UPI@suffix>` (the bank suffix is
  kept because it's a signal), account/card numbers → `<ACCT>`, names → `<NAME>`, OTP digits →
  `<OTP>`. **Scam URLs and domains are kept** (they're evidence, not personal data), but stored
  defanged (`hxxp://…`).
- Screenshots: store only the redacted image (faces, contact names and numbers blurred) or only the
  OCR text. Decided per contributor's consent.
- Every row carries `consent_status` and `privacy_review_status` (spec §7.2). Rows without both
  don't enter any split.

## 2. Record schema (v0)

Spec §7.2 plus the fields the question registry needs:

```json
{
  "id": "bsb-000123",
  "modality": "sms | whatsapp | email | screenshot",
  "language": "en | hi-Deva | hi-Latn | mixed",
  "text": "…masked text…",
  "image_ref": null,
  "sender": {"type": "dlt_header | phone | lookalike_header | unknown", "value_masked": "VM-HDFCBK"},
  "label": "scam | legitimate | ambiguous",
  "category": "banking_impersonation",
  "intent": "credential_collection | payment_extraction | malware_install | data_harvest | none",
  "signals": {"urgency": true, "otp_request": false, "link_present": true, "...": "..."},
  "scores": {"risk": 4, "urgency": 3, "impersonation_strength": 3},
  "evidence_spans": [[34, 61, "account_suspension_threat"]],
  "template_id": "kyc-suspend-07",
  "provenance": "real | synthetic | public:<dataset>",
  "annotators": ["r1", "r2"], "agreement": true, "annotation_confidence": "high | medium | low",
  "label_source": "human_blind | human_corrected | human_confirmed | fable_unreviewed",
  "model_prelabels": {"fable": "…", "opus": "…", "route_reason": "disagreement | low_conf | rule | test | audit | none"},
  "collected_at": "2026-12-01", "consent_status": "…", "privacy_review_status": "…",
  "split": "train | val | test | test_unseen | test_adversarial"
}
```

## 3. Question registry (v1, fixed)

Every question has an ID, a type, a definition annotators follow, and the field it's trained from.
**About 25 questions; one forward pass can answer all of them** (the backbone runs once; the head
is cheap).

### Choice

| ID | Options | Definition |
|---|---|---|
| `C.verdict` | scam · legitimate · unknown | Overall call. `unknown` = an annotator couldn't decide from the content alone. |
| `C.category` | the 12 taxonomy categories (spec §7.1) | Best-fitting category; `legitimate` and `unknown` included. |
| `C.intent` | credential_collection · payment_extraction · malware_install · data_harvest · none | What the sender wants the recipient to do. |
| `C.channel_claimed` | bank · government · courier · employer · tech_company · telecom · person · none | Who the message *claims* to be from. |

### Noul (yes/no)

| ID | Question |
|---|---|
| `N.impersonation` | Does the sender claim to be an organisation or authority? |
| `N.otp_request` | Does it ask the recipient to share an OTP, PIN or password? |
| `N.payment_request` | Does it ask the recipient to pay, transfer or approve a UPI collect request? |
| `N.link_action` | Does it push the recipient to open a link or download an app? |
| `N.apk_or_remote_access` | Does it push installing an APK or a screen-sharing/remote-access app? |
| `N.urgency` | Does it impose a deadline or threat of loss? |
| `N.too_good` | Does it promise unusual rewards (prize, refund, high returns, easy job)? |
| `N.secrecy` | Does it tell the recipient not to tell anyone or not to contact the official channel? |
| `N.sender_mismatch` | Is the claimed organisation inconsistent with the sender ID or link domain? |
| `N.kyc_threat` | Does it threaten account/SIM/service suspension over KYC or verification? |
| `N.call_back` | Does it push calling an unverified number? |
| `N.official_channel_ok` | Does it direct the recipient only to official channels (official app/site/helpline)? *(a legitimacy signal)* |
| `N.escalate` | Should a human review this before the user acts? *(trained from annotator flags)* |

### Score (ordinal, 0–4)

| ID | Scale |
|---|---|
| `S.risk` | 0 = clearly safe … 4 = clearly fraudulent. Anchors: 0 genuine with no ask; 1 genuine with an ask through official channels; 2 ambiguous; 3 likely scam; 4 explicit credential/payment theft. |
| `S.urgency` | 0 no time pressure … 4 explicit immediate threat. |
| `S.impersonation_strength` | 0 none … 4 convincing brand/authority imitation (names, logos-in-text, lookalike domains). |

**Score semantics** (spec §4.2 requirement): each score has written anchors (above); the model
predicts a distribution over 0–4; the reported value is the expected level, and the full
distribution is returned too.

### Consistency constraints (`L_consistency`)

Soft penalties during training, and also checked at evaluation:

1. `P(C.verdict = scam)` ≈ 1 − P(C.category ∈ {legitimate, unknown}).
2. `N.otp_request` or `N.apk_or_remote_access` high ⇒ `S.risk` ≥ 3 likely.
3. `N.official_channel_ok` high ⇒ `N.link_action` to a non-official domain is low.
4. `E[S.risk]` is monotone with `P(C.verdict = scam)`.

We report the **coherence rate** (fraction of outputs violating none of these) as a metric. The
"Do System One Decisions Add Up?" paper (doc 02) shows this is a real failure mode.

### Mapping to the spec §8 output

`decision.classification` ← `C.verdict`; `decision.category` ← `C.category`;
`decision.risk_probability` ← calibrated P(scam); `signals` ← the Noul questions above threshold;
`intent.primary` ← `C.intent`; `uncertainty.abstain` ← abstention policy; `escalation.required` ←
`N.escalate` or abstain.

## 4. Splits

- 70/15/15 **by template group**, not by row. Near-duplicates (MinHash ≥ 0.8) stay in the same split.
- Separate `test_unseen` (held-out templates and categories) and `test_adversarial`.
- Stratified by language and label so every slice has enough examples. Minimum **≥60 real examples
  per language slice in test**, or that slice's numbers are reported as "insufficient data".
