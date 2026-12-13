# 01 · What a System One decision model is (a primer)

*Written for someone new to decision models. Read this first; the rest of the plan uses these terms.*

## The one-paragraph version

A chatbot like ChatGPT answers by **writing text**, one token at a time. A **System One decision
model** answers by **returning numbers**: you give it an input and a *typed question* ("is this an
OTP theft attempt? yes/no"), and in a **single forward pass** it returns a probability, e.g.
`P(yes) = 0.93`. It never writes a sentence. That makes it fast (milliseconds, not seconds), cheap,
easy to validate (the output is always a well-formed number, never a hallucinated paragraph), and,
if trained properly, **calibrated**: when it says 0.9, it's right about 90% of the time.

The name comes from Kahneman's "System 1" (fast, intuitive) vs "System 2" (slow, deliberate)
thinking. An LLM that "thinks step by step" is System 2. ScamLens is System 1: glance at the
message, give a calibrated gut call, and say "I don't know" when it shouldn't guess.

## The three question types ("primitives")

These come from **Jev**, a closed decision model by TypeSafe AI, and are now used across the field
(Laya, JEV-27B and others copy the same shape).

| Primitive | Question form | Output | ScamLens example |
|---|---|---|---|
| **Noul** (yes/no) | "Is X true?" | P(yes); P(no) = 1 − P(yes) | "Does this message ask for an OTP?" → 0.97 |
| **Choice** | "Which of these options?" | A probability for each option, summing to 1 | "Which category?" → banking_impersonation 0.81, upi_fraud 0.12, legitimate 0.04, unknown 0.03 |
| **Score** | "How much, on this scale?" | A probability per level on an ordered scale; the score is the probability-weighted average | "How urgent is the tone, 0–4?" → 3.4 |

"Noul" is just Jev's name for a yes/no question. Nothing deeper.

## How it works inside (no maths)

```
 message text ──► [ encoder / backbone ] ──► one vector that "summarises" the message
                                                 │
 question ID ────► [ question embedding ] ───────┤
                                                 ▼
                                         [ decision head ]
                                                 │
                         ┌───────────────────────┼───────────────────────┐
                    Noul: 1 number          Choice: k numbers        Score: L numbers
                    → sigmoid               → softmax                → softmax over levels
```

1. **Backbone.** Any language model (an encoder like BERT, or a decoder like Qwen) reads the
   message and produces a vector.
2. **Question conditioning.** The question is either written into the input as text ("Question:
   does this ask for an OTP?"), or looked up as an ID from a fixed list. The plan uses a **fixed
   list** for v1; see doc 04 for why.
3. **Decision head.** A small network turns (message vector + question) into the probabilities. In
   JEV-27B this "decision block" is only 0.4% of the parameters. The backbone does the
   understanding and the head does the deciding.

**The key idea for ScamLens:** you read the message once and ask many questions of the same vector
(category, OTP?, link?, urgency score, abstain?). That's the "shared decision representation" in the
spec.

## Calibration: the part that actually matters

A classifier that says "scam, 0.99" for everything is useless even if it's often right. What we want:

- **Calibration**: among all the times the model says ~0.8, about 80% should be correct. We measure
  this with **ECE** (expected calibration error, lower is better) and **Brier score** (squared error
  of the probability, lower is better), and plot **reliability diagrams**.
- **Temperature scaling**: the standard fix. After training, learn one number *T* on held-out data
  and divide the model's raw scores by it. It's cheap and usually works well, and it's mandatory for
  us.
- **Abstention**: if the calibrated probability is between, say, 0.35 and 0.65, the model returns
  "unknown / insufficient evidence" rather than a guess. We tune the band on validation data to hit
  a target error rate. This is "selective prediction".

The decision-model literature has a warning here. Independent audits found that **Laya's shipped
confidences are uncalibrated**: 26% of its answers at ≥0.9 confidence were wrong, and its own model
card says so. Out-of-the-box decision models are not trustworthy probability machines, and the
calibration step is not optional.

## Known weaknesses of decision models (and what they mean for us)

These come from recent independent studies (references in doc 02):

| Weakness | What it means for ScamLens |
|---|---|
| **Order sensitivity**: reordering the Choice options changes the answer | Train with shuffled option order, and test for it |
| **Wording sensitivity**: rephrasing the question flips answers | Fixed question registry for v1, so we control the wording |
| **Natural-context flips**: irrelevant text in the input changes decisions | Adversarial test set: legitimate-looking padding around scams |
| **Multilingual collapse**: Laya scored 0/10 on Hindi intents with 60 labels | We **must** evaluate Hindi and Hinglish separately; English accuracy says nothing about Hindi |
| **Choice vs per-option Noul**: asking one yes/no per option and renormalising was better calibrated than one Choice | Cheap to compare; include it as an experiment |
| **Uncalibrated shipped confidence** | Temperature scaling + per-language calibration reports |

## How this differs from "just a classifier"

A standard fine-tuned classifier (BERT + softmax over 12 categories) is *one* Choice question
hard-wired. A decision model generalises that idea in three ways:

1. **Many questions, one backbone.** You can add a question ("does this mention a courier?") by
   adding a question ID and some labels, without retraining the whole thing.
2. **Typed outputs with an enforced contract.** Noul/Choice/Score, validated against a schema.
3. **Calibration and abstention are part of the contract**, not an afterthought.

Our research question (spec §15) is whether this framing beats a plain classifier on the same data.
That's why **S1-A, a plain classifier, is the baseline we have to beat.** If the decision framing
doesn't win on accuracy, calibration or flexibility, we should say so honestly.

## Glossary

| Term | Meaning |
|---|---|
| Backbone / encoder | The pretrained network that turns text into vectors |
| Decision head / block | The small network that turns vectors into Noul/Choice/Score probabilities |
| Forward pass | One run of the network on an input; System One = one pass, no text generation |
| ECE | Expected calibration error: average gap between confidence and accuracy |
| Brier score | Mean squared error between the predicted probability and the 0/1 outcome |
| Temperature scaling | Post-hoc calibration: divide logits by a learned constant *T* |
| Selective risk | Error rate on the examples the model chose *not* to abstain on |
| Coverage | Fraction of examples the model answers rather than abstains on |
| Pretraining | Teaching a model language from raw text (no labels) |
| Fine-tuning | Adapting a pretrained model to a task with labelled examples |
| LoRA | Fine-tuning only small add-on matrices; cheap in memory |
| MLM | Masked-language-model pretraining (BERT-style): predict hidden words |
| Causal LM | Next-token pretraining (GPT/Qwen-style); what Zorp's `mlx_train.py` does |
