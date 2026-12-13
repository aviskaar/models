# ScamLens System One — model card

**Status:** no model has been trained yet. This card will be filled in when the first checkpoint is
evaluated on BharatScamBench. Per `specs/architecture.md` section 11, no performance claims are made
before the benchmark has been run.

| Field | Value |
|---|---|
| Candidates | S1-A (multilingual encoder baseline), S1-B (compact generative), S1-C (System One decision model) |
| Intended use | Flag likely fraudulent SMS / messaging / transcript text for Indian users; English and Hindi first |
| Not intended for | Automated blocking or account action without human review; accusing named individuals |
| Training data | BharatScamBench (pilot: 500 reviewed examples; not yet built) |
| Evaluation | See `specs/architecture.md` section 11 and `specs/safety.md` |
| Results | — |
| Calibration | — |
| Known limitations | — |
