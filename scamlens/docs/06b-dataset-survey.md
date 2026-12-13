# 06b · Dataset survey: what real data exists

*Surveyed 2026-11-29. I downloaded and profiled each dataset rather than relying on its card: row
counts, labels, duplicates, sample rows, and cross-dataset overlap. Licences are as stated by each
dataset's publisher. An aggregator's licence doesn't override the licences of the data it copied.*

## Licensing decision this survey has to respect (D12)

- **Track B (pretrained from scratch in Zorp) will be released under MIT, free for commercial use.**
- **Track A (fine-tuned mmBERT) won't be released that way.**

So **every source used to train Track B must allow commercial use and redistribution of a model
trained on it.**

| Licence | OK for the MIT model? |
|---|---|
| MIT, Apache-2.0, CC0 | ✓ |
| CC BY 4.0 | ✓, with attribution in the model card |
| OpenRAIL, CC BY-NC, "research only", or no licence stated | ✗, Track A only (or not at all) |

Data written by an LLM (synthetic sets) also carries its generator's terms. The same goes for our
own Claude Fable pre-labels: check Anthropic's commercial terms on using model outputs to train
models before the MIT release. A scam classifier is unlikely to be a competing product, but confirm
it rather than assume.

## Bottom line

1. **There's no large, real, permissively licensed dataset of Indian scam messages in Hindi or
   Hinglish.** All the Hindi/Hinglish public data I found is synthetic or machine-translated.
2. **The best real source is the IMC 2025 "Fishing for Smishing" dataset (CC BY 4.0).** About
   **8,200 real, India-linked scam SMS**, reported by users, with personal data already masked.
   Mostly English, and scams only.
3. **Real legitimate Indian messages are scarce.** About 1,400 (chats plus telecom promos), and no
   public set of real bank OTP, debit alert or delivery messages.
4. **So your own 500-message collection should focus on what public data lacks:** real Hindi and
   Hinglish scams, and real legitimate transactional messages (bank alerts, OTPs, deliveries,
   bills). English bank-KYC scams are already well covered.

## Tier 1: real data to use

| Dataset | Rows | What's in it | Licence | Track B (MIT)? | Use |
|---|---|---|---|---|---|
| **IMC 2025 "Fishing for Smishing"** (Agarwal et al.), [GitHub](https://github.com/reportsmishing/Smishing-Dataset-IMC25) | 33,869 total; **~8,236 India-linked** (3,729 on Indian networks plus Indian brands) | Real smishing reported on public forums. Top brands: SBI (3,913), Paytm (994), HDFC (964), Airtel, electricity-bill scams. Fields: date, sender type, network, text, English translation, language, scam type, persuasion "lures". URLs, phones and dates are masked as `<URL>`, `<PHONE_NUMBER>`, `<DATE_TIME>`. Hindi: 175 rows | **CC BY 4.0** | ✓ (attribute) | **Core real scam source**, train + test. Dates allow a **time-based "unseen campaign" split**. |
| **scam-ham-india** (carnageiron), [HF](https://huggingface.co/datasets/carnageiron/scam-ham-india) | 2,272 (1,377 ham / 895 spam) | Real Indian chats ("Hi Sir, I'm new to trading…"), real telecom promos (Vi, JioCinema, Myntra), some synthetic scam rows. Some encoding damage. **"spam" here mostly means marketing, not fraud** | Apache-2.0 (upstream source not named) | ⚠ only once the upstream source is confirmed | Real **legitimate** Indian messages and legit promos as hard negatives. **Needs relabelling** (promo ≠ scam). 75% overlaps with ScamShield's "Indian_Telecom_SMS" slice. |
| **UCI SMS Spam Collection**, [UCI](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | 5,574 | Real ham/spam, UK + Singapore, 2000s era | CC BY 4.0 | ✓ (attribute) | Small share of generic legitimate chat. Not Indian. Its spam is mostly premium-rate. |
| **SMS Phishing Dataset** (Mishra & Soni 2022), [Mendeley](https://data.mendeley.com/datasets/f45bkkt8pr) | 5,971 (4,844 ham / 489 spam / 638 smishing) | Ham/spam/smishing labels; Indian authors | **Licence not confirmed** (blank in indexed page) | ? | Check the live page's licence and overlap with UCI before use. |

## Tier 2: synthetic data (training only, never test)

| Dataset | Rows | Notes | Licence | Track B? |
|---|---|---|---|---|
| **indian-scam-sms-synthetic-audited** (Ridham115), [HF](https://huggingface.co/datasets/Ridham115/indian-scam-sms-synthetic-audited) | 1,580 (797 scam / 783 safe) | Best synthetic set: Hinglish, Hindi, Telugu, Bengali, Marathi; **hard negatives** (real-looking bank/courier/job messages that aren't scams); label audit trail. Written by Gemini and gpt-oss-120b | CC BY 4.0 | ✓ (attribute; check Gemini output terms) |
| **ScamShield "Synthetic_Tier_C"** slice (sidzzz07), [HF](https://huggingface.co/datasets/sidzzz07/scamshield-dataset) | 3,720 | Hindi + Hinglish bank alerts and scams, realistic formats; generator not stated | MIT (as stated) | ⚠ generator unknown |
| **scam_ham_india_14_languages** (anmolshrivastav), [HF](https://huggingface.co/datasets/anmolshrivastav/scam_ham_india_14_languages) | 14,000 (1,000 per language) | Synthetic, balanced, 14 Indian languages. Hindi slice useful | MIT | ✓ |
| **india-spam-sms** (CloveAI), [HF](https://huggingface.co/datasets/CloveAI/india-spam-sms) | 20,010 | Template-generated: **only 28% unique after masking digits**. `sahil456838/india-spam-sms` is a byte-identical copy | MIT | ✓, but use a small dedup'd sample only |

## Tier 3: usable with caution

| Dataset | Issue | Use |
|---|---|---|
| ScamShield "Smishing_Dataset" slice (sidzzz07) | 55,475 rows. About **6,800 look like real Indian scams** (Paytm/SBI KYC, masked `XXXXXXXXXX`), but the text has been **lemmatised** ("account have be block") and the original source isn't named. The MIT tag is the aggregator's | Track A training only, at most. Not Track B, not test |

## Avoid

| Dataset | Why |
|---|---|
| Shade63/scam-classification-multiclass | Synthetic ("Generated by ML Intern"), clean templates, **no licence stated** |
| haxrits/ScamShield-IN | OpenRAIL (use restrictions). Only 578 of 8,066 rows are labelled SMS; the rest are unrelated chatbot prompts. Labels noisy (home-loan ad = "fraud", real-estate ad = "legit") |
| ysangam/Indian_Cyber_Scam_PhoneCall_Hinglish | Call-transcript snippets, **7% unique**: heavily templated |
| ScamShield "Kaggle_Hindi_Merged" slice | **Machine-translated UCI**, not real Hindi ("QAVAT!" for "URGENT!", pounds as currency) |
| gupta7050/multilingual-phishing-detection (GitHub) | No licence; Hindi/Hinglish "created for this project" with no provenance |
| SmishTank (1,090, mostly US) | No licence stated |
| IEEE DataPort "Spam SMS in Hindi" (3,894) | Spam/ham only, licence behind login; recheck later |

## Things to get right when combining sources

- **Deduplicate across sources.** 75% of carnageiron is inside ScamShield, and CloveAI = sahil456838.
  Without cross-source dedup, the same message lands in train and test.
- **"Spam" ≠ "scam".** Several sets label legitimate marketing from registered senders as spam.
  ScamLens's `C.verdict` is about fraud, so marketing is `legitimate` (or a separate promo category
  if we add one). Relabel on import.
- **Masking mismatch.** IMC masks URLs and phone numbers; other sets don't. Normalise everything the
  same way (doc 03 §4), or the model learns "`<URL>` token = scam dataset".
- **Positives vs negatives come from different sources.** If all real scams come from IMC and all
  real legit messages from carnageiron/UCI, a model can learn *which dataset* a message came from.
  The 500 own-collection rows (both classes, same pipeline) and the synthetic hard negatives are what
  break that shortcut.

## Proposed v0 mix

| Bucket | Source | Approx. rows | Splits |
|---|---|---|---|
| Real Indian scams (English) | IMC 2025 India-linked | ~8,200 | train / val / test (time-based split) |
| Real legit Indian | carnageiron ham + relabelled promos | ~1,400–2,000 | train / val / test |
| Real legit generic | UCI ham (sample) | ~2,000 | train / val |
| **Real Hindi/Hinglish, both classes** | **Your 500-message collection** | 500 | **mostly test** (doc 09) |
| Synthetic hard negatives + Hindi/Hinglish | Ridham115, anmolshrivastav (hi), Synthetic_Tier_C | ~5,000 | train only |
| Synthetic from our own generator | doc 06 §1 | 6–10K | train only |

## Asks

1. **Weight your 500 CSV toward Hindi/Hinglish and real legitimate transactional messages.** That's
   the gap no public dataset fills.
2. Confirm the Mishra & Soni licence on Mendeley, or drop it.
3. Confirm Anthropic's terms allow training the MIT model on Claude Fable pre-labels (doc 09).
