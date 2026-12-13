# ScamLens System One

> **Released:** a 42.2M-parameter scam-message classifier for English, Hindi and Hinglish, pretrained from scratch on one Mac. Macro F1 0.978 ± 0.003, 2.1% false alarms, 3.6 ms p95.
>
> - **Model and loader:** [huggingface.co/aviskaar-lab/scamlens-system-one-42m](https://huggingface.co/aviskaar-lab/scamlens-system-one-42m)
> - **Paper:** source in [`paper/`](paper/), in arXiv moderation
> - **Training framework:** [Zorp RL Studio](https://github.com/aviskaar/zorp), changes in [aviskaar/zorp#383](https://github.com/aviskaar/zorp/pull/383)

A compact decision model for spotting digital fraud in Indian messaging (English and Hindi first). It
answers three kinds of question over one shared representation of the input:

- **Choice**: which of these alternatives best fits? Returns a probability distribution that
  includes an explicit `unknown`.
- **Score**: how strongly does the input show a documented property, such as urgency?
- **Noul**: a yes/no probability. Only P(yes) is stored, so P(yes) + P(no) = 1 always holds.

The full design is in [`specs/architecture.md`](specs/architecture.md). ScamLens lives inside the
Aviskaar `models/` repo but is a separate Python project. It does not import the Aviskaar code model.

## Planning docs

The 10-day plan (2026-11-30 → 2026-12-09) and its research are in [`docs/`](docs/). Read them in
this order: 01 primer → 04 fine-tune vs pretrain (the main decision) → 06 data + question registry
→ 06b dataset survey → 07 ten-day plan → 08 decisions → 09 annotation workflow. Doc 00 is the
original spec, which is also kept as `specs/architecture.md`. All decisions D1–D13 were agreed on
2026-11-30.

## Status

Roadmap phases 1–2 (contracts and schemas) are done. Dataset v0 is built from public data, and the
n-gram floor baseline is trained. Neural models are next.

```bash
python -m scamlens.data.build        # import, mask, dedupe, add adversarial + garbled rows, split, validate
python -m scamlens.baselines.ngram   # floor baseline; report in <data root>/reports/
```

| Path | Contents |
|---|---|
| `scamlens/data/importers.py` | IMC 2025, carnageiron (ham only), UCI (ham only), Ridham115, adversarial templates |
| `scamlens/data/normalize.py` | One masking vocabulary for every source: `<URL> <PHONE> <EMAIL> <ACCT> <DATE> <NUM>` |
| `scamlens/data/adversarial.py` | 41 hand-written templates; labels set in code; whole templates held out for validation |
| `scamlens/data/augment.py` | Garbled copies (typos, OCR noise, look-alike letters, Hinglish spellings, spacing, emoji), equal rate for both labels |
| `scamlens/eval/metrics.py` | Gate metrics: macro-F1, false alarms, ECE, Brier, latency, novelty slice |
| `scamlens/baselines/ngram.py` | Floor baseline |

| Path | Contents |
|---|---|
| `scamlens/core/contracts.py` | Choice / Score / Noul query and result types, `DecisionModel` protocol |
| `scamlens/core/taxonomy.py` | The 12 BharatScamBench categories |
| `specs/output-schema.json` | Model output contract (v0.1) |
| `scamlens/inference/validate.py` | `validate_output()`: schema checks, plus checks that evidence quotes the input exactly and that fields agree with each other |
| `benchmark/schema/record.schema.json` | BharatScamBench record schema (v0.1) |
| `scamlens/bench.py` | Record validation and detection of campaigns or near-duplicates that leak across splits |
| `specs/taxonomy.md`, `specs/safety.md` | Draft annotation taxonomy and safety requirements |

## Setup

```bash
cd scamlens
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e '.[dev]'
pytest
```

Check a dataset file:

```bash
python -m scamlens.bench benchmark/pilot/pilot.jsonl
```

## Data

Datasets and checkpoints are not committed (see `.gitignore` and `specs/architecture.md` section 9.4).
They live on an external drive, under the directory named by `SCAMLENS_DATA_ROOT` (required; for example `/Volumes/<drive>/scamlens`):

```
data/raw/        downloaded public datasets, untouched
data/processed/  BharatScamBench JSONL after import, masking and splitting
checkpoints/     model weights
runs/            training logs and metrics
reports/         evaluation reports
```

Code finds these through `scamlens.paths`. If the drive isn't mounted, it fails with a clear error
instead of quietly writing to the internal disk.
