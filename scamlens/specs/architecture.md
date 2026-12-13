# ScamLens System One
## Technical Architecture & Engineering Design Document

**Version:** 0.1  
**Status:** Proposed — Ready for implementation planning  
**Project:** Zorp RL Studio  
**Benchmark:** BharatScamBench  
**Target application:** ScamLens Bharat  
**Development hardware:** Mac mini M4 Pro, 64 GB unified memory, 512 GB SSD, macOS 27  
**Architecture philosophy:** System One — fast, learned, probabilistic decision intelligence.

---

# 1. Vision

ScamLens is a specialized System One decision model designed to recognize, evaluate and classify potentially fraudulent digital interactions.

Unlike conventional conversational AI systems, ScamLens is not designed primarily to generate explanations or perform extended reasoning.

It learns to make fast decisions from contextual patterns, evaluate competing hypotheses, estimate probabilities and recognize uncertainty.

The central research question:

**Can we train a compact, specialized model to develop reliable, fast, probabilistic intuition for digital fraud detection?**

ScamLens will initially focus on digital fraud patterns prevalent in India, with multilingual support beginning with English and Hindi.

# 2. Design Principles

1. Decision-first: optimize for decisions rather than conversational responses.
2. Probabilistic: predictions must represent uncertainty.
3. Contextual: recognize relationships and patterns, not merely keywords.
4. Generalizable: identify variations of known fraud patterns and previously unseen campaigns.
5. Selective: abstain when evidence is insufficient.
6. Efficient: prioritize local inference and low latency.
7. Reproducible: every experiment must be measurable and versioned.
8. Privacy-preserving: minimize collection, processing and retention of personal information.

# 3. System Architecture

ScamLens consists of five principal components:

1. Input representation.
2. Shared decision representation.
3. Decision primitives.
4. Calibration and abstention.
5. Structured decision interface.

## 3.1 Architecture diagram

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

## 3.2 Input layer

Supported initial inputs:

- SMS and messaging text.
- WhatsApp message exports or copied text.
- OCR-extracted screenshot content.
- Parsed URL metadata.
- Call and voice-note transcripts.

The model initially operates on normalized text and structured contextual features.

OCR and audio transcription are separate preprocessing components. They are not assumed to be learned capabilities of the first model checkpoint.

## 3.3 Shared decision representation

The core model converts the input into a learned representation.

This representation should encode:

- Semantic relationships.
- Contextual intent.
- Communication patterns.
- Manipulation strategies.
- Suspicious behavioral signals.
- Relevant contextual relationships.

The representation should be reusable across multiple decision questions.

The research hypothesis is that a shared learned representation can support multiple decision primitives more efficiently than independent classifiers.

# 4. Decision Primitive Architecture

ScamLens will implement three fundamental decision operations inspired by the Jev decision-model approach.

These are model capabilities, not merely API labels.

## 4.1 Choice

Select the most likely alternative from a defined set.

Example:

Question: Which category best explains this message?

Alternatives:
- Banking impersonation.
- UPI fraud.
- Legitimate banking communication.
- Unknown.

Output:
- Selected alternative.
- Probability distribution over alternatives.
- Decision confidence and uncertainty metadata.

The model should support an explicit unknown alternative.

## 4.2 Score

Evaluate the strength of a specified property.

Examples:

- How strongly does the message exhibit urgency?
- How strongly does it resemble an OTP theft attempt?
- How much evidence supports a payment-fraud hypothesis?

Output:
- Numeric score.
- Defined score semantics.
- Calibration metadata where applicable.

A Score must have a documented target and interpretation. It must not be an arbitrary confidence number.

## 4.3 Noul

Return a probabilistic yes/no judgment.

Examples:

- Is the sender attempting to impersonate a bank?
- Is this message attempting to obtain an OTP?
- Is the communication encouraging an unsafe payment?

Output:
- Probability of yes.
- Probability of no.
- Calibration metadata.

For binary decisions:

P(yes) + P(no) = 1.

The model must not confuse a probability estimate with certainty.

## 4.4 Decision interface

Proposed conceptual interface:

    Choice(input, question, alternatives) -> Distribution

    Score(input, question, target_definition) -> Value

    Noul(input, question) -> Probability

The same input representation should be reusable for multiple questions.

# 5. Model Architecture

## 5.1 Initial research architecture

ScamLens S1-C will be the primary experimental candidate.

Proposed structure:

- Input embedding and encoder.
- Shared decision representation.
- Decision-conditioned query representation.
- Choice prediction operation.
- Score prediction operation.
- Noul prediction operation.
- Calibration component.
- Abstention component.

The architecture must support different decision questions over the same input.

## 5.2 Model candidates

Three candidates will be evaluated:

**S1-A: Multilingual encoder baseline**

A conventional pretrained encoder with a classification head.

Purpose: establish a strong, inexpensive baseline.

**S1-B: Compact generative model**

A small pretrained language model adapted for structured decision outputs.

Purpose: evaluate the benefit of generative representations.

**S1-C: Purpose-built System One model**

A shared decision representation with Choice, Score and Noul operations.

Purpose: investigate whether decision-conditioned learning provides advantages over conventional classification.

## 5.3 Initial parameter targets

- S1-A: 100M–500M.
- S1-B: 0.5B–3B.
- S1-C: 50M–300M initially.

These are experimental ranges, not fixed requirements.

# 6. Training Architecture

Training will be coordinated through Zorp RL Studio.

## Phase 1: Dataset preparation

Create BharatScamBench with examples covering:

- Fraudulent communications.
- Legitimate communications.
- Ambiguous communications.
- Adversarial variations.
- Multilingual examples.

Initial pilot: 500 independently reviewed examples.

Expansion target: 14,000 examples.

## Phase 2: Supervised decision learning

Train the model to answer Choice, Score and Noul queries.

Use multi-task learning with an initial objective:

L_total = λ_choice L_choice + λ_score L_score + λ_noul L_noul + λ_consistency L_consistency

Loss weights will be experimentally tuned.

Score targets require well-defined annotation semantics.

Probability targets should reflect defensible labels or probabilistic annotation, not arbitrary numbers assigned by annotators.

## Phase 3: Calibration

Evaluate:

- Reliability diagrams.
- Expected calibration error.
- Brier score.
- Selective prediction performance.

Evaluate calibration independently across languages and scam categories.

## Phase 4: Preference optimization

Develop preference pairs emphasizing:

- Evidence-supported judgments.
- Correct uncertainty.
- Appropriate abstention.
- Resistance to superficial keyword matching.
- Consistency across decision primitives.

## Phase 5: Reinforcement learning

RL is an experimental phase rather than a prerequisite.

Only introduce it after:

- The supervised baseline is stable.
- The evaluation set is reliable.
- Reward signals are verifiable.
- Reward hacking can be monitored.

# 7. BharatScamBench

BharatScamBench is the primary evaluation foundation.

## 7.1 Taxonomy

Initial categories:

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

## 7.2 Dataset schema

Each record should contain:

- Example ID.
- Input content.
- Input modality.
- Language.
- Classification label.
- Fraud category.
- Attacker intent.
- Manipulation signals.
- Evidence spans.
- Annotation provenance.
- Annotation confidence.
- Collection date.
- Licensing and consent status.
- Privacy review status.
- Dataset split.

## 7.3 Evaluation splits

Use:

- Training: 70%.
- Validation: 15%.
- Test: 15%.

Keep related campaign templates and near-duplicates within the same split.

Create a separate unseen-campaign test set to evaluate generalization.

# 8. Model Output Contract

Example structured output:

    {
      "schema_version": "0.1",
      "decision": {
        "classification": "suspicious",
        "category": "banking_impersonation",
        "risk_probability": 0.91
      },
      "signals": [
        "urgency",
        "account_suspension_threat",
        "external_kyc_link"
      ],
      "intent": {
        "primary": "credential_collection"
      },
      "uncertainty": {
        "abstain": false
      },
      "escalation": {
        "required": true
      }
    }

This is an illustrative schema, not an actual prediction.

The output contract must distinguish:

- Model probability.
- Calibration quality.
- Classification.
- Supporting evidence.
- Abstention.
- Escalation.

The application must validate model output before presenting it to users.

# 9. Local Hardware and Runtime

## 9.1 Primary hardware

Mac mini M4 Pro:

- 64 GB unified memory.
- 512 GB internal SSD.
- macOS 27.

## 9.2 Development stack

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

## 9.3 Memory budget

Planning allocation:

- Model and tensors: 26 GB.
- Operating system and applications: 12 GB.
- Data processing: 6 GB.
- Evaluation: 8 GB.
- Safety headroom: 12 GB.

These allocations are flexible and must be measured during actual experiments.

## 9.4 Storage

Internal SSD:
- Source code.
- Development environments.
- Active experiments.

External SSD, recommended 2 TB:
- Datasets.
- Model checkpoints.
- Training artifacts.
- Evaluation reports.
- Model releases.

Do not commit large datasets or checkpoints to Git.

# 10. Zorp Integration

Zorp is the execution and deployment infrastructure.

ScamLens must remain independent of the underlying model runtime.

Proposed integration:

    Zorp
      |
      +-- ScamLens Runtime
      |     |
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

The inference contract should be stable even if the model implementation changes.

# 11. Evaluation Metrics

Primary metrics:

- Choice accuracy.
- Choice log loss.
- Noul Brier score.
- Noul calibration error.
- Score prediction error.
- False-positive rate.
- Precision and recall.
- Selective risk.
- Abstention quality.
- Evidence-grounding rate.
- Cross-language generalization.
- p50 and p95 latency.
- Memory consumption.

Safety evaluation:

- Unsupported fraud accusations.
- Unsafe recommendations.
- Fabricated evidence.
- Overconfident predictions.
- Failure to abstain.
- Adversarial robustness.

No performance claims should be made before the benchmark has been run.

# 12. Repository Structure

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

# 13. Implementation Roadmap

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

# 14. Initial Acceptance Criteria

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

# 15. Research Positioning

**ScamLens: A Specialized System One Decision Model for Multilingual Digital Fraud Detection**

The research investigates whether a compact model trained for decision-conditioned probabilistic judgment can provide efficient, reliable fraud-detection intelligence without relying on extended generative reasoning.

The central contribution is the decision-learning architecture and its evaluation methodology, not simply the application of a pretrained model to scam classification.

BharatScamBench provides the benchmark.

Zorp RL Studio provides the training and experimentation framework.

Zorp provides the execution infrastructure.

ScamLens Bharat demonstrates the resulting model.

---

**Guiding statement**

ScamLens does not aim to think longer about every message.

It aims to learn when and how to make the right decision quickly — and when not to make one at all.
