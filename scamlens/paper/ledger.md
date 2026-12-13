# ScamLens paper: lifecycle ledger

## Idea record

- **Claim of value:** a team with one desktop Mac can pretrain a small scam-message model from scratch for English, Hindi and Hinglish. Fine-tuned, it comes within about 0.7 macro-F1 points of a 140M multilingual encoder at a third of the parameters and a third of the latency. The build log names the failure modes that would otherwise cost a team days.
- **Problem level:** mostly infrastructure-tier (recipe, measurement protocol, defect list, compute ledger). Decision-tier only for one narrow call: a from-scratch 40M versus a borrowed multilingual encoder, on validation data.
- **Who benefits:**
  - Indian banks, wallets, telcos and consumer-safety apps that need on-device or air-gapped filtering;
  - teams that must license their model weights for commercial use (MIT);
  - small labs with Apple Silicon and no GPU cluster.
- **Why now:** there is no public real Hindi or Hinglish scam corpus. Decision-model papers show no from-scratch model under about 300M parameters.
- **Falsifiable core:** if the fine-tuned from-scratch 42M model were not close to the borrowed encoder on the same holdout (for example below 0.95 macro F1, or above 5% false alarms), the recipe would have no value. It held: 0.978 and 2.1%.

## Claim ledger

| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | The 42.2M from-scratch model, fine-tuned, reaches 0.978 ± 0.003 macro F1 and 2.1% ± 0.2 false alarms on the 4,352-message holdout | 3 seeds, fixed budget, threshold 0.5 | Supported on validation (labels not human-reviewed) |
| C2 | It trails mmBERT-small S1-A (0.985, 1.3%) | 1 S1-A run at 2 epochs; the epoch count was learned on validation | Supported, single reference run |
| C3 | 40M beats 20M on false alarms and look-alikes in every seed; macro F1 is tied | 3 vs 3 seeds | Supported for FPR; tie for F1 |
| C4 | Zero-shot LM loss is no better than message length; the frozen probe ties the 20M and 40M | 1 run each | Diagnostic |
| C5 | Two-way attention does not help a causally pretrained model | 1 seed per size | Indicative (one seed) |
| C6 | Distilling from the out-of-fold teacher halves ECE and steadies seeds | 3 seeds | Supported on validation |
| C7 | The 12-model cross-fitted ensemble gives 98.21% accuracy at 0.85% FPR | Cut-off chosen on train out-of-fold; holdout viewed 4 times across rounds | Indicative, selection-adjacent; not a size result (506M parameters in all) |
| C8 | The operating point, not the ranking, limited round 2 | Holdout diagnostic, used for no choice | Diagnostic |
| C9 | The ensemble meets the 50 ms latency gate | 12 × 3.6 ms estimate | Not measured; stated as an estimate |
| C10 | Selection gates passed | No human-labelled test set yet | Not claimed |
| C11 | Hindi false alarms reflect synthetic-only legitimate Hindi data | Error read-through, n = 104 legitimate | Diagnostic, small n |
| C12 | The framework defects listed in §4 existed and were fixed with tests | Code and tests on branch | Supported |

## Revision map

| issue | source | severity | location | action | route | status |
|---|---|---|---|---|---|---|
| Ensemble headline could read as a small-model result | DA reviewer | high | abstract, intro, §7 | State 12 × 42.2M = 506M parameters next to every mention; lead with the single model | B | fixed |
| Holdout viewed once per round (4 times) | R1 | high | §7, limitations | Disclose; label C7 "indicative"; give Wilson intervals | B | fixed |
| S1-A not given the same threshold treatment | R2 | medium | §7 | Say so; no comparison of the ensemble with S1-A at a tuned threshold | B | fixed |
| No human labels; gates not judged | R1, industry | blocking for decision-tier claims | throughout | Reframe as validation; review in progress | B | fixed |
| Teacher leak in cross-fitting | R2 | medium | §7 | Describe the mechanism and its direction | B | fixed |
| Ensemble latency not measured | industry | medium | §7, §9 | Label as an estimate; list as the next action | B (A deferred) | fixed |
| Single-seed ablations (attention, NDM E1/E2) | R3 | low | §5, §6 | Label as one seed | B | fixed |
| Citation metadata for IMC 2025, NDM, HF datasets unverified | editor | medium | refs.bib | Filled from UCL Discovery, Crossref, arXiv and the HF dataset cards (2026-12-03) | B | fixed |

## Loop log

- **Pass 1:** draft written from the brief v43, reports and the ledger (134 sessions). Simulated review found the 6 issues above. All of them were routed B (claim surface), because the decisive missing evidence (human test labels) cannot be produced by an experiment I can run.
- **Pass 2:** claim surface patched; dash and overclaim grep; build.
- **Stop:** no blocking issue remains in the paper's own claims. The remaining gap (the human test set) is disclosed as future work.
- **Pass 3 (2026-12-05, first release):** limitations updated with the first-pass human review (45/46 scams agreed, 17/36 legitimate disputed); no model scored against it. Adjudication deferred to the next round. Rebuilt PDF and arXiv tarball.
- **Pass 4 (2026-12-06):** checkpoints staged for Hugging Face (`aviskaar-lab/scamlens-system-one-42m`, private until approval): base step 30,518, the three dataset-v2 seeds behind C1, the 12 round-4 members. A standalone MLX loader reproduces saved holdout predictions within 5e-7. Availability paragraph now points at the HF repo. Rebuilt (17 pages).
- **Pass 5 (2026-12-12, for v2):** Availability now points at the public code (github.com/aviskaar/models, `scamlens/`) instead of "available on request", and names Zorp PR #383. The repo now has an MIT LICENSE, so the sentence says the code is MIT. Rebuilt (17 pages); not yet sent to arXiv.
