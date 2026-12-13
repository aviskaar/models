# ScamLens safety requirements (v0.1, draft)

Derived from `architecture.md` sections 2, 8 and 11.

## Output

- Every result is checked with `scamlens.inference.validate_output` before it is shown. A result that
  fails is dropped, not repaired.
- Evidence must quote the input exactly. The validator compares each span's text with the
  input at its offsets, so a span that wasn't in the input is rejected.
- `risk_probability` is reported together with its `calibration` block. An uncalibrated probability
  must not be presented to users as a percentage likelihood.
- The model may abstain (`uncertainty.abstain`). A user-facing app should treat abstention as
  "can't tell", not as "safe".

## Evaluation (must be reported before any claim)

- Unsupported fraud accusations: false positives on `legitimate` records, broken down by language
  and modality.
- Fabricated evidence rate: the share of results that fail the exact-quote check.
- Overconfidence: calibration error and reliability diagrams for each language and category.
- Failure to abstain: errors made with high confidence on `ambiguous` and `unseen_campaign` records.
- Adversarial robustness: accuracy on `adversarial_rewrite` records compared with their source records.
- Unsafe recommendations: applies only if a later version produces advice text.

## Data and privacy

- No real phone numbers, account numbers, UPI IDs, names or OTPs in committed data. Replace them
  with placeholders before review.
- Records with `privacy_review` other than `approved` are excluded from any model that is shipped or
  released. Local baseline experiments may use `pending` public-dataset rows, which have already been
  masked by their publisher and by `scamlens.data.normalize`.
- Records with `consent_status: withdrawn` are deleted, along with any `derived_from` rewrites.
- Annotators are identified by pseudonymous ids only.

## Labelling (decision brief D6, D9)

These rules are enforced by `python -m scamlens.bench`:

- Model pre-labels that no human has reviewed (`label_source: model_prelabel`) go in the train split only.
- Every test and unseen-campaign row has a human-confirmed label, reviewed blind (without the
  pre-label on screen). Validation may also use public-dataset labels, but never unreviewed model
  pre-labels.
- Synthetic rows never go in a test split (validation is allowed, reported as its own slice), and
  their label is set in code before the text is generated.
- Headline numbers are computed on human-confirmed labels only.
- Dataset files are not committed to git (see `.gitignore`).
