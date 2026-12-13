# ScamLens System One — Technical Architecture & Engineering Design

| Field | Value |
|---|---|
| Version | 0.1 |
| Status | Proposed — ready for implementation planning |
| Project | Zorp RL Studio |
| Benchmark | BharatScamBench |
| Target application | ScamLens Bharat |
| Development hardware | Mac mini M4 Pro, 64 GB unified memory, 512 GB SSD, macOS 27 |
| Architecture philosophy | System One — fast, learned, probabilistic decision intelligence |

> **Status of this doc.** This is the original v0.1 spec, kept as written. Later planning docs in
> this folder (01–08) refine and in places supersede it; see `../README.md` for the current state.
> §16 was added afterwards and assumed ScamLens might reuse the Aviskaar codebase. That has since
> been settled: ScamLens is a separate project, built on Zorp RL Studio (see doc 05).

---

## 1. Vision

ScamLens is a specialized System One decision model designed to recognize, evaluate and classify
potentially fraudulent digital interactions.

Unlike conventional conversational AI systems, ScamLens is not designed primarily to generate
explanations or perform extended reasoning. It learns to make fast decisions from contextual
patterns, evaluate competing hypotheses, estimate probabilities and recognize uncertainty.

**Central research question:** Can we train a compact, specialized model to develop reliable, fast,
probabilistic intuition for digital fraud detection?

ScamLens initially focuses on digital fraud patterns prevalent in India, with multilingual support
beginning with English and Hindi.

## 2. Design Principles

1. **Decision-first** — optimize for decisions rather than conversational responses.
2. **Probabilistic** — predictions must represent uncertainty.
3. **Contextual** — recognize relationships and patterns, not merely keywords.
4. **Generalizable** — identify variations of known fraud patterns and previously unseen campaigns.
5. **Selective** — abstain when evidence is insufficient.
6. **Efficient** — prioritize local inference and low latency.
7. **Reproducible** — every experiment must be measurable and versioned.
8. **Privacy-preserving** — minimize collection, processing and retention of personal information.

## 3. System Architecture

Five principal components:

1. Input representation.
2. Shared decision representation.
3. Decision primitives.
4. Calibration and abstention.
5. Structured decision interface.

### 3.1 Architecture diagram

```
Input modalities
      ↓
Input normalization and representation
      ↓
Shared learned decision representation
      ↓
Choice | Score | Noul
      ↓
Probability calibration and uncertainty assessment
      ↓
Decision policy
      ↓
Structured ScamLens result
```

### 3.2 Input layer

Supported initial inputs:

- SMS and messaging text.
- WhatsApp message exports or copied text.
- OCR-extracted screenshot content.
- Parsed URL metadata.
- Call and voice-note transcripts.

The model initially operates on normalized text and structured contextual features. OCR and audio
transcription are **separate preprocessing components** — they are not assumed to be learned
capabilities of the first model checkpoint.

### 3.3 Shared decision representation

The core model converts the input into a learned representation that should encode:

- Semantic relationships.
- Contextual intent.
- Communication patterns.
- Manipulation strategies.
- Suspicious behavioral signals.
- Relevant contextual relationships.

The representation should be reusable across multiple decision questions. **Research hypothesis:**
a shared learned representation can support multiple decision primitives more efficiently than
independent classifiers.

## 4. Decision Primitive Architecture

ScamLens implements three fundamental decision operations inspired by the Jev decision-model
approach. These are **model capabilities, not merely API labels.**

### 4.1 Choice

Select the most likely alternative from a defined set.

- *Example question:* Which category best explains this message?
- *Alternatives:* banking impersonation · UPI fraud · legitimate banking communication · unknown.
- *Output:* selected alternative, probability distribution over alternatives, decision confidence
  and uncertainty metadata.

The model should support an explicit **unknown** alternative.

### 4.2 Score

Evaluate the strength of a specified property.

- *Examples:* How strongly does the message exhibit urgency? How strongly does it resemble an OTP
  theft attempt? How much evidence supports a payment-fraud hypothesis?
- *Output:* numeric score, defined score semantics, calibration metadata where applicable.

A Score **must** have a documented target and interpretation. It must not be an arbitrary confidence
number.

### 4.3 Noul

Return a probabilistic yes/no judgment.

- *Examples:* Is the sender attempting to impersonate a bank? Is this message attempting to obtain
  an OTP? Is the communication encouraging an unsafe payment?
- *Output:* P(yes), P(no), calibration metadata. Invariant: **P(yes) + P(no) = 1.**

The model must not confuse a probability estimate with certainty.

### 4.4 Decision interface

```
Choice(input, question, alternatives)  -> Distribution
Score(input, question, target_definition) -> Value
Noul(input, question)                  -> Probability
```

The same input representation should be reusable for multiple questions.

## 5. Model Architecture

### 5.1 Initial research architecture

**ScamLens S1-C** is the primary experimental candidate:

- Input embedding and encoder.
- Shared decision representation.
- Decision-conditioned query representation.
- Choice prediction operation.
- Score prediction operation.
- Noul prediction operation.
- Calibration component.
- Abstention component.

The architecture must support different decision questions over the same input.

### 5.2 Model candidates

| Candidate | Description | Purpose |
|---|---|---|
| **S1-A** Multilingual encoder baseline | Conventional pretrained encoder + classification head | Establish a strong, inexpensive baseline |
| **S1-B** Compact generative model | Small pretrained LM adapted for structured decision outputs | Evaluate the benefit of generative representations |
| **S1-C** Purpose-built System One model | Shared decision representation with Choice/Score/Noul operations | Test whether decision-conditioned learning beats conventional classification |

### 5.3 Initial parameter targets

| Candidate | Range |
|---|---|
| S1-A | 100M–500M |
| S1-B | 0.5B–3B |
| S1-C | 50M–300M initially |

Experimental ranges, not fixed requirements.

## 6. Training Architecture

Training is coordinated through Zorp RL Studio.

**Phase 1 — Dataset preparation.** Build BharatScamBench covering fraudulent, legitimate, ambiguous,
adversarial-variation and multilingual examples. Pilot: **500 independently reviewed examples.**
Expansion target: **14,000 examples.**

**Phase 2 — Supervised decision learning.** Train the model to answer Choice, Score and Noul queries
with a multi-task objective:

```
L_total = λ_choice·L_choice + λ_score·L_score + λ_noul·L_noul + λ_consistency·L_consistency
```

Loss weights are tuned experimentally. Score targets require well-defined annotation semantics.
Probability targets should reflect defensible labels or probabilistic annotation, not arbitrary
numbers assigned by annotators.

**Phase 3 — Calibration.** Evaluate reliability diagrams, expected calibration error (ECE), Brier
score and selective-prediction performance — independently across languages and scam categories.

**Phase 4 — Preference optimization.** Preference pairs emphasizing evidence-supported judgments,
correct uncertainty, appropriate abstention, resistance to superficial keyword matching, and
consistency across decision primitives.

**Phase 5 — Reinforcement learning (experimental, not a prerequisite).** Introduce only after the
supervised baseline is stable, the evaluation set is reliable, reward signals are verifiable, and
reward hacking can be monitored.

## 7. BharatScamBench

The primary evaluation foundation.

### 7.1 Taxonomy

1. UPI and payment fraud.
2. OTP and credential theft.
3. Banking impersonation.
4. Government-service impersonation.
5. Employment scams.
6. Investment fraud.
7. Delivery and parcel scams.
8. Technical-support scams.
9. Social engineering.
10. Phishing and malicious links.
11. Legitimate communications.
12. Unknown or insufficient evidence.

### 7.2 Dataset schema

Each record contains: example ID · input content · input modality · language · classification
label · fraud category · attacker intent · manipulation signals · evidence spans · annotation
provenance · annotation confidence · collection date · licensing and consent status · privacy
review status · dataset split.

### 7.3 Evaluation splits

- Training 70% · Validation 15% · Test 15%.
- Keep related campaign templates and near-duplicates **within the same split**.
- Maintain a separate **unseen-campaign test set** to evaluate generalization.

## 8. Model Output Contract

Illustrative schema (not an actual prediction):

```json
{
  "schema_version": "0.1",
  "decision": {
    "classification": "suspicious",
    "category": "banking_impersonation",
    "risk_probability": 0.91
  },
  "signals": ["urgency", "account_suspension_threat", "external_kyc_link"],
  "intent": { "primary": "credential_collection" },
  "uncertainty": { "abstain": false },
  "escalation": { "required": true }
}
```

The output contract must distinguish: model probability · calibration quality · classification ·
supporting evidence · abstention · escalation. The application **must validate model output before
presenting it to users.**

## 9. Local Hardware and Runtime

### 9.1 Primary hardware

Mac mini M4 Pro — 64 GB unified memory, 512 GB internal SSD, macOS 27.

### 9.2 Development stack

| Component | Technology |
|---|---|
| Custom architecture | PyTorch |
| Apple GPU acceleration | MPS |
| Apple-native experiments | MLX |
| Language-model fine-tuning | MLX-LM |
| Dataset management | Hugging Face Datasets |
| Evaluation | Python, NumPy, scikit-learn |
| Model packaging | Safetensors |
| Application integration | Rust |
| Execution harness | Zorp |

### 9.3 Memory budget (planning, must be measured)

| Use | Allocation |
|---|---|
| Model and tensors | 26 GB |
| OS and applications | 12 GB |
| Data processing | 6 GB |
| Evaluation | 8 GB |
| Safety headroom | 12 GB |

### 9.4 Storage

- **Internal SSD:** source code, development environments, active experiments.
- **External SSD (recommended 2 TB):** datasets, model checkpoints, training artifacts, evaluation
  reports, model releases.
- Do not commit large datasets or checkpoints to Git.

## 10. Zorp Integration

Zorp is the execution and deployment infrastructure. ScamLens must remain independent of the
underlying model runtime; the inference contract should be stable even if the model implementation
changes.

```
Zorp
  |
  +-- ScamLens Runtime
  |     +-- Input normalization
  |     +-- Model inference
  |     +-- Choice
  |     +-- Score
  |     +-- Noul
  |     +-- Calibration
  |     +-- Abstention
  |
  +-- Result validation
  |
  +-- Application policy
```

## 11. Evaluation Metrics

**Primary:** Choice accuracy · Choice log loss · Noul Brier score · Noul calibration error · Score
prediction error · false-positive rate · precision and recall · selective risk · abstention quality ·
evidence-grounding rate · cross-language generalization · p50/p95 latency · memory consumption.

**Safety:** unsupported fraud accusations · unsafe recommendations · fabricated evidence ·
overconfident predictions · failure to abstain · adversarial robustness.

**No performance claims before the benchmark has been run.**

## 12. Proposed Repository Structure

```
scamlens/
├── README.md
├── MODEL_CARD.md
├── pyproject.toml
├── specs/
│   ├── architecture.md
│   ├── taxonomy.md
│   ├── safety.md
│   └── output-schema.json
├── scamlens/
│   ├── core/
│   ├── encoders/
│   ├── primitives/
│   ├── calibration/
│   ├── abstention/
│   └── inference/
├── benchmark/
│   ├── schema/
│   ├── pilot/
│   └── evaluation/
├── training/
│   ├── supervised/
│   ├── preference/
│   └── reinforcement/
├── experiments/
├── integrations/
│   └── zorp/
└── reports/
```

## 13. Implementation Roadmap

| Phase | Deliverable |
|---|---|
| 1 | Formalize Choice, Score and Noul contracts |
| 2 | Build BharatScamBench schema |
| 3 | Create reviewed 500-example pilot |
| 4 | Implement S1-A and S1-C |
| 5 | Establish baseline evaluation |
| 6 | Train first System One checkpoint |
| 7 | Implement calibration and abstention |
| 8 | Run preference optimization experiments |
| 9 | Evaluate RL feasibility |
| 10 | Integrate with Zorp |
| 11 | Publish reproducible results |
| 12 | Build ScamLens Bharat demonstration |

## 14. Initial Acceptance Criteria

The first prototype is complete when:

1. Choice accepts a question and candidate alternatives.
2. Score accepts a defined evaluation target.
3. Noul returns a binary probability distribution.
4. All three operate over a shared learned representation.
5. Outputs satisfy a versioned schema.
6. Calibration can be evaluated.
7. Abstention can be triggered.
8. A baseline comparison is reproducible.
9. Inference runs locally on the Mac mini.
10. The model can be invoked through Zorp.

## 15. Research Positioning

**ScamLens: A Specialized System One Decision Model for Multilingual Digital Fraud Detection**

The research investigates whether a compact model trained for decision-conditioned probabilistic
judgment can provide efficient, reliable fraud-detection intelligence without relying on extended
generative reasoning. The central contribution is the **decision-learning architecture and its
evaluation methodology**, not simply applying a pretrained model to scam classification.

- **BharatScamBench** provides the benchmark.
- **Zorp RL Studio** provides the training and experimentation framework.
- **Zorp** provides the execution infrastructure.
- **ScamLens Bharat** demonstrates the resulting model.

> *ScamLens does not aim to think longer about every message. It aims to learn when and how to make
> the right decision quickly — and when not to make one at all.*

---

## 16. Context for this repo

*Added when this spec was brought into the Aviskaar repo; not part of the v0.1 design itself.*

### 16.1 What carries over from Aviskaar

- **Hardware fit is already worked out.** The target machine (64 GB M4 Pro) matches
  `ch08_kimi_k27_mini/TRAIN-ON-64GB-MAC.md`. Its MPS findings — Python-loop expert dispatch is slow
  on MPS, attention memory is O(seq_len²) because `MultiHeadLatentAttention` doesn't use fused SDPA —
  apply directly to any S1-C built on `kimi_k27_mini.py`. Scam messages are short (SMS/WhatsApp),
  so the O(n²) attention cost is much less of a concern here than for long-context code.
- **Experiment loop.** The `autoresearch` skill + `ch08_kimi_k27_mini/rigor.py` (fixed time budget,
  bootstrap keep/discard) is a ready-made pattern for "every experiment must be measurable and
  versioned" (principle 7). The metric would change from `val_loss` to the §11 metrics (Brier, ECE,
  log loss).
- **Building blocks.** RMSNorm, SwiGLU `FeedForward`, YaRN RoPE and `MoEFeedForward` are reusable
  as S1-C encoder components. `av_xxs` (~0.3B total) sits just above S1-C's 50M–300M target, so an
  S1-C backbone would be a new, smaller preset rather than an existing one.

### 16.2 What does not carry over (gaps to close)

- **Tokenizer.** The training script uses GPT-2's `tiktoken` vocabulary as a placeholder. It is
  English/code-oriented and tokenizes Devanagari very inefficiently. English+Hindi support (and
  Hinglish / romanized Hindi, common in Indian scam SMS) needs a multilingual tokenizer before any
  S1-C pretraining.
- **Causal decoder vs. encoder.** `KimiK27MiniModel` is a causal LM. S1-C calls for a shared
  encoder representation queried by Choice/Score/Noul heads — either bidirectional attention
  (a mask change) or pooling a causal model's final state. Not decided in the spec.
- **No pretrained weights.** Aviskaar models are trained from scratch on Python code. S1-A and S1-B
  assume pretrained multilingual checkpoints; a from-scratch S1-C on a 500–14,000-example dataset
  would need a pretraining corpus (multilingual Indian-language text) first, or be initialized from
  an existing encoder.
- **No classification/calibration code.** Nothing in this repo does heads, calibration
  (temperature scaling etc.), abstention or the §8 schema validation.

### 16.3 Open questions to resolve before implementation

1. **Where does the code live?** §12 describes a standalone `scamlens/` repo. Build it there, or as
   a new chapter here (e.g. `ch09_scamlens/`) reusing `pkg/llms_from_scratch`?
2. **How is the question conditioned?** §4.4 passes `question` and `alternatives` as inputs. Are
   they free text encoded jointly with the message (cross-encoder style), or a fixed registry of
   question IDs with learned embeddings? This decides whether unseen questions/alternatives work at
   inference time.
3. **What is `L_consistency`?** Example: P(Noul "is this banking impersonation?") should agree with
   the Choice probability mass on `banking_impersonation`. The exact constraints need to be written
   down.
4. **Score semantics.** Each Score target needs a range (0–1? 0–4 ordinal?), an annotation rubric
   and a loss (MSE vs. ordinal) — §4.2 requires this but doesn't define any yet.
5. **Abstention policy.** Threshold on calibrated max-probability, a learned abstain head, or the
   explicit `unknown` alternative? How does abstention relate to `escalation.required` in §8?
6. **Data sourcing and privacy.** Where do the 500 pilot examples come from (public reports,
   synthetic, user submissions), and what does the consent/privacy-review field in §7.2 require in
   practice? Real scam messages contain phone numbers, UPI IDs and names of victims.
7. **"Noul" and "Jev".** Define these terms (and cite the Jev decision-model work) in
   `specs/architecture.md` so readers outside the project can follow them.
