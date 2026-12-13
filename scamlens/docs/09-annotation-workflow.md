# 09 · Annotation workflow: Claude Fable pre-labels, humans review

*Decided 2026-11-29: the ~500 real messages are pre-labelled by **Claude Fable**. The less certain
ones are reviewed by two people (you and your partner, half each) in a shared labelling artifact,
working from a CSV of the dataset. This doc turns that into a workflow that still produces an honest
test set.*

## 1. Two problems with "review only the low-confidence ones"

1. **An LLM's self-reported confidence isn't calibrated.** That's the same failure doc 01 describes
   for Laya: confident and wrong. If routing depends only on Fable saying "I'm 0.95 sure", its
   confident mistakes never reach a human, and they become ground truth.
2. **If the test set is Fable's labels, we're measuring agreement with Fable**, not correctness.
   A model that copies Fable's blind spots would score well. Headline numbers need human-confirmed
   labels.

Neither problem kills the plan. They change *what gets routed to humans* and *which labels can go
into the test set*.

## 2. The workflow

```
CSV (500 real messages, PII-masked)
   │
   ├─► Pass 1: Claude Fable  ─┐   same question registry (doc 06 §3),
   ├─► Pass 2: Claude Opus 5.5 ┘   structured JSON output, options in shuffled order
   │
   ├─► Routing (in code, not by asking the model):
   │      route to a human if ANY of:
   │        a. Fable and Opus disagree on C.verdict or C.category
   │        b. Fable's own confidence < 0.8, or it chose "ambiguous/unknown"
   │        c. the labels break a consistency rule (doc 06 §3, e.g. OTP request but risk ≤ 1)
   │        d. the row is assigned to a TEST split                ← every test row is human-reviewed
   │        e. a random 10% audit sample of the remaining rows    ← measures Fable's real error rate
   │
   ├─► Human review in the labelling artifact (you / partner, ~half each)
   │      - 50 overlap rows labelled by BOTH, independently → agreement score
   │      - test and audit rows labelled BLIND first (Fable's answer hidden until you submit)
   │      - other routed rows: Fable's answer shown, accept or correct
   │      - disagreements on overlap rows: resolved together
   │
   └─► Export CSV with final labels + where each label came from
```

### Why a second model pass

Two independent passes (Fable and Opus 5.5) disagreeing is a much better "this one is hard" signal
than one model's stated confidence. It's cheap (doc §5) and needs no human time. If you'd rather use
Fable only, run Fable twice with the Choice options in a different order, and route rows where the
answers differ. Weaker, but still better than self-confidence alone.

### Why blind review for test and audit rows

If a reviewer sees "Fable says: scam (0.93)" first, they'll tend to agree with it (anchoring). For
the rows we use to *measure* things (test set, audit sample, overlap), the reviewer labels first and
then sees Fable's answer. For other routed rows, showing Fable's answer saves time and is fine.

## 3. Expected human workload

| Bucket | Rows (est.) | Mode |
|---|---|---|
| Test split (15% of 500, all reviewed) | ~75 | Blind |
| Model disagreement / low confidence / rule violations | ~80–150 | Fable shown |
| Random 10% audit of the rest | ~30 | Blind |
| Overlap (labelled by both people) | 50 (counted twice) | Blind |
| **Total review decisions** | **~240–300**, i.e. ~120–150 each | |

At ~1 minute per message, that's **about 2–3 hours per person** instead of 8–10. Hindi/Hinglish
rows take longer; budget accordingly.

**Increase the test share if you can.** 75 test rows split across three languages is thin (doc 06
asks for ≥60 real test rows per language). If time allows, review ~180 test rows (60 per language)
and accept that the training set is mostly Fable-labelled.

## 4. Where each label came from (new field)

Every row gets a `label_source`:

| `label_source` | Meaning | Allowed in |
|---|---|---|
| `human_blind` | A person labelled it without seeing the model's answer | train, val, **test** |
| `human_corrected` | A person saw Fable's label and changed it | train, val, test |
| `human_confirmed` | A person saw Fable's label and accepted it | train, val (test only if we accept anchoring risk; default no) |
| `fable_unreviewed` | Fable + Opus agreed, confident, no rule broken, not sampled | **train only** |

The **audit sample** tells us how often `fable_unreviewed` labels are wrong. If that error rate is
above ~5%, either review more rows or treat training labels as noisy (e.g. label smoothing).

**Zorp rule check (updates D6):** `fable_unreviewed` labels are model-authored. Under Zorp's ADR
0063/0143 that's the line it draws for its own feedback loop. Proposal: allow them **only in
training**, always tagged, and report results with and without them. Test labels are always
human-sourced. You confirm this one (doc 08, D6).

## 5. Claude API setup for the pre-labelling pass

*Planning facts only (no code yet), from the Claude API reference, current as of 2026-11:*

| Item | Choice |
|---|---|
| Model | `claude-fable-5-2` (Claude Fable 5.2) for pass 1; `claude-opus-5-5` for pass 2 |
| Output | **Structured outputs** (`output_config.format` with a JSON schema = the question registry), so every answer parses and every field is filled |
| Thinking / effort | Fable 5.2 always thinks. Set effort explicitly; start at `medium` and measure on 20 rows before running all 500 |
| Volume | **Message Batches API**: 500 requests, asynchronous, **50% cheaper**. Results come back in any order; key them by row id |
| Caching | Put the annotation guide + registry in a fixed system prompt so it's cached across all 500 requests |
| Refusals | Check `stop_reason` for `refusal` on every result. Scam texts can trip safety classifiers. Server-side fallbacks aren't supported on Batches, so refused rows go straight to human review |
| Cost (rough) | Fable 5.2 is $8 / $40 per million input/output tokens (Opus 5.5: $4 / $20), halved by Batches. For 500 short messages with a cached guide, both passes together should be **tens of dollars**. Measure on the 20-row trial first |
| Data handling | Fable 5.2 requires 30-day data retention (it isn't available under zero data retention). **Mask PII before sending**, and say in the consent note that messages are processed by Anthropic's API |

## 6. The labelling artifact (spec)

A shared page you and your partner both open. It doesn't exist yet; I'll build it once you confirm
this workflow.

- **Import:** the routed rows from the pre-labelling CSV, each assigned to you or your partner
  (alternating, with the 50 overlap rows assigned to both).
- **Per row:** the masked message, sender type, language. Questions grouped as Verdict → Category →
  yes/no signals → scores, with the annotation guide's definitions one tap away.
- **Blind rows** hide Fable's answer until you submit. **Assisted rows** show it pre-filled for
  accept/correct.
- **Shared state:** both people's progress is saved centrally, so either of you can see counts per
  person, per language and per bucket, and the overlap agreement score once both have finished.
- **Disagreement queue:** overlap rows where you disagree, to resolve together.
- **Export:** a CSV with `final_label`, all registry fields, `label_source`, reviewer, and timestamps.

## 7. Schedule impact (doc 07)

- **Day 1:** finalise the annotation guide and question registry; mask the CSV; run the 20-row
  Fable trial; build the labelling artifact.
- **Day 2:** batch pre-label all 500 (both passes); routing; import into the artifact.
- **Days 2–4:** human review, ~2–3 h each. Overlap first, so agreement problems surface early.
- **Day 5:** adjudicate, export, freeze. This is earlier than the old plan's Day 5–6 for 300
  double-reviewed rows, and it takes less human time.
