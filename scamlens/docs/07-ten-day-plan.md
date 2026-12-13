# 07 · Ten-day plan

**Window:** Day 1 = Mon 2026-11-30 → Day 10 = Wed 2026-12-09.
**Deliverable on Day 10:** a ScamLens checkpoint that is **ready to serve**:

- `model.safetensors` + `tokenizer.json` + `question_registry.json` + `calibration.json` +
  `output-schema.json` + `MODEL_CARD.md`
- served locally on the Mac mini through Zorp's registry at `POST /v1/decide`
- accepting **pasted text or a screenshot**, returning the validated spec §8 schema
- with an evaluation report: Track A vs Track B vs baselines, and the selection rule applied

**One machine, so time-share it.** The Mac runs the Track B pretrain for ~1 day (Days 4–5).
Track A fine-tunes are short and fit around it.

## Day by day

| Day | Date | Design / data (people) | Mac compute | Exit criterion |
|---|---|---|---|---|
| **1** | Mon 11-30 | Settle doc 08 decisions. Write the **final design document** (this folder → `10-final-design.md`). Finalise annotation guide; mask the 500-row CSV; 20-row Fable trial; build the labelling artifact (doc 09). Licence check of public datasets. | — | Final design approved; labelling artifact ready |
| **2** | Tue 12-01 | Batch pre-label all 500 (Fable + Opus passes), route, import into the artifact; human review starts (overlap rows first). Import + remap public datasets; synthetic generator spec and first 2K rows. | OCR bake-off on ~50 real screenshots (doc 03) | OCR engine chosen; ≥2K synthetic rows; annotation guide done |
| **3** | Wed 12-02 | Assemble the pretraining corpus (~1B tokens, doc 04); dedup against test templates. Human review continues (~2–3 h per person in total, doc 09). | **Zorp:** train tokenizer (16K BPE), measure chars/token per script. Throughput benchmark → resize Track B. 20M sanity pretrain (~6 h, overnight). **Track A:** Laya-multilingual zero-shot + mmBERT-small plain classifier (S1-A) on public + synthetic data | Tokenizer done; real tok/s measured; first baseline numbers |
| **4** | Thu 12-03 | Synthetic rows to ~8K; rendered screenshots. Human review finishes. Build the eval harness (metrics + slices). | **Zorp: start Track B ~40M pretrain** (~22 h). Track A: decision-head runs alongside | Pretrain running with `"data": "real"`; Track A decision model v0 |
| **5** | Fri 12-04 | Overlap disagreements adjudicated; audit-sample error rate for unreviewed Fable labels computed; export final labelled CSV. | Pretrain finishes. Track A sweeps (vocab-trimmed vs full, Choice vs per-option Noul, loss weights) | Pretrained base checkpoint in the Zorp registry; Track A best config |
| **6** | Sat 12-05 | Freeze **test sets** (real, unseen-campaign, adversarial). No more test changes after this. | Track B decision fine-tune (causal vs bidirectional). Track A final fine-tune on frozen train/val | Both tracks have decision models |
| **7** | Sun 12-06 | Abstention policy + escalation rule written up. | Calibration: temperature per primitive, per-language reports; abstention band tuned for target selective risk | Calibrated models; reliability diagrams |
| **8** | Mon 12-07 | **Model selection** using doc 04's fixed rule. Error analysis per slice. | Full evaluation on all test sets; latency + memory measurement; screenshot end-to-end test | Winner chosen; eval report draft |
| **9** | Tue 12-08 | Model card, safety evaluation notes (unsupported accusations, overconfidence, failures to abstain). | Package; serve via Zorp registry at `/v1/decide`; schema validation; quantised (int8) variant check | `/v1/decide` works for text + screenshot |
| **10** | Wed 12-09 | Final report: results, what worked, what didn't. Demo. | Buffer for reruns | **Shipped** |

## Critical path and risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Unreviewed Fable labels wrong more often than expected | Medium | Noisy training labels | Random 10% blind audit measures it; review more rows if error > 5% (doc 09) |
| Too few human-labelled **test** rows per language | Medium-high | Thin per-language claims | Review ≥60 test rows per language if time allows; otherwise report "insufficient data" for that slice |
| Track B pretrain bug found late | Medium | Lose a day | 20M sanity run on Day 3; check samples and loss at hour 1 of the main run |
| Mac throughput lower than planned | Medium | Track B smaller | Resize on Day 3 from measured tok/s (doc 04 table) |
| Hindi OCR poor | Medium | Screenshot Hindi slice weak | Pick by CER on Day 2; `ocr_unreliable` response and abstention |
| Track B fails the gates | Medium-high | Track A ships | That's why Track A exists; report Track B results honestly |
| Zorp engineering (doc 05 G1, G5, G6) takes longer | Medium | Late serving | Track A can be trained outside Zorp first; port in Days 8–9 |
| Synthetic data leaks into test | Low if enforced | Inflated numbers | Provenance field + automated split checks |

## Explicitly out of scope for these 10 days

Preference optimisation (Phase 4), RL (Phase 5), free-text questions, native vision encoder (M2),
voice/call transcripts, the Rust app integration beyond Zorp's loopback server, and public release.
These are the next milestone.
