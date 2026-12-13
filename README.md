# Aviskaar Models

Small models trained from scratch, on hardware a single team can own. This repository holds two projects:

| Project | What it is | Status |
|---|---|---|
| [**ScamLens System One**](scamlens/) | A 42.2M-parameter scam-message classifier for English, Hindi and Hinglish, pretrained from scratch on one Mac | **Released**: weights, paper, code |
| [**Aviskaar**](#aviskaar) | A family of small code models (0.3B to 6.4B) that reimplement the Kimi-K2.7-Code architecture at trainable scale | In development |

---

## 📣 New: ScamLens System One

**ScamLens System One** tells you whether a text message is a scam. It reads English, Hindi in Devanagari, and Hinglish (Hindi typed in Latin letters). We trained the tokenizer, the 42.2M-parameter decoder and the decision head from scratch on **one Apple M4 Pro Mac mini**, using only commercially licensed data. The weights are MIT.

| | |
|---|---|
| **Macro F1** | 0.978 ± 0.003 (3 seeds) |
| **False alarms** | 2.1% ± 0.2 single model; 0.85% with a 12-model ensemble |
| **Latency** | 3.6 ms p95 per message on the Mac |
| **Compared with** | mmBERT-small (141M, ~3T pretraining tokens): 0.985 / 1.3%. ScamLens has under a third of the parameters and under a third of the latency |
| **Compute** | 18 h pretraining on 1.0B tokens; 33.7 h for the whole project |

- **Model:** [huggingface.co/aviskaar-lab/scamlens-system-one-42m](https://huggingface.co/aviskaar-lab/scamlens-system-one-42m). Base model, three fine-tuned seeds, the 12-model ensemble, the tokenizer and a self-contained MLX loader.
- **Paper:** *ScamLens System One: Pretraining a 42M-Parameter Scam-Message Detector for English, Hindi and Hinglish from Scratch on a Single Mac*, by Aditya Karnam Gururaj Rao and Arjun Jaggi. It is in arXiv moderation; the source is in [`scamlens/paper/`](scamlens/paper/).
- **Framework:** trained with [Zorp RL Studio](https://github.com/aviskaar/zorp). The fixes it needed are in [aviskaar/zorp#383](https://github.com/aviskaar/zorp/pull/383).
- **Code and design:** [`scamlens/`](scamlens/) has the data pipeline, BharatScamBench builder, training drivers and evaluation; [`scamlens/docs/`](scamlens/docs/) has the design record.

```bash
pip install mlx tokenizers huggingface_hub
hf download aviskaar-lab/scamlens-system-one-42m --local-dir scamlens-model && cd scamlens-model
python scamlens_mlx.py "Dear customer, your KYC has expired. Update at http://bit.ly/x or your account will be blocked."
```

> **Caveat:** all reported numbers use labels from the source datasets, not yet verified by people. Human adjudication of the holdout is in progress. See the model card and the paper's limitations section.

---

## Aviskaar

Aviskaar (आविष्कार, "invention" or "discovery") is a family of small, code-focused language models: **Aviskaar-XXS / XS / S / M / L**, from 0.3B to 6.4B total parameters. It reimplements the architecture of a 230B-parameter frontier code model, Kimi-K2.7-Code:
- QLoRA-decomposed / multi-head latent attention;
- YaRN-scaled RoPE;
- sigmoid-routed sparse MoE with a shared expert.

The point is a scale you can train from scratch on a single rented GPU or a Mac with 48GB+ of unified memory. A laptop CPU is enough to check the wiring.

Start with [`docs/aviskaar/AVISKAAR-MODELS-BROCHURE.md`](docs/aviskaar/AVISKAAR-MODELS-BROCHURE.md) (or the PDF) for the rationale. Then:
- [`KIMI-K2.7-MINI-SPEC.md`](docs/aviskaar/KIMI-K2.7-MINI-SPEC.md) documents the architecture.
- [`KIMI-K2.7-MINI-COST-ESTIMATE.md`](docs/aviskaar/KIMI-K2.7-MINI-COST-ESTIMATE.md) covers hardware and training costs. It explains why long-context (128K/256K) training needs an attention-kernel change first, not just a bigger GPU.

### Presets

| Variant | Total params | Active params | Target hardware |
|---|---|---|---|
| Aviskaar-XXS | 0.29B | 0.11B | Any laptop CPU/GPU |
| Aviskaar-XS | 1.34B | 0.32B | Single 48-64GB unified-memory machine (Apple Silicon) |
| Aviskaar-S | 3.74B | 0.93B | Rented 24GB+ GPU (offloaded optimizer) or 80GB-class GPU |
| Aviskaar-M | 4.80B | 1.09B | Rented 80GB-class GPU |
| Aviskaar-L | 6.41B | 1.53B | Rented 80GB-class GPU |

### Quickstart

```bash
python3.12 -m venv .venv   # torch has no 3.13/3.14 wheels yet as of writing
source .venv/bin/activate
pip install -r requirements.txt
```

Get a real training corpus:

```bash
cd ch08_kimi_k27_mini/data
python fetch_corpus.py --target-mb 100 --out aviskaar_python_corpus.txt
cd ..
```

Train Aviskaar-XXS, the smallest preset. The full walkthrough is in [`TRAIN-AVISKAAR-XXS.md`](ch08_kimi_k27_mini/TRAIN-AVISKAAR-XXS.md).

```bash
mkdir -p checkpoints
PYTHONPATH=../pkg python 01_train_kimi_mini.py \
  --variant av_xxs \
  --data-path data/aviskaar_python_corpus.txt \
  --context-length 1024 \
  --batch-size 8 \
  --max-steps 1000 \
  --log-every 20 \
  --eval-every 100 \
  --eval-batches 5 \
  --save-every 100 \
  --save-path checkpoints/aviskaar_xxs.pt
```

To resume, pass `--resume-from checkpoints/aviskaar_xxs.pt`. To sample from a checkpoint, run `02_generate.py --checkpoint checkpoints/aviskaar_xxs.pt --prompt "def "`.

Run the test suite:

```bash
PYTHONPATH=pkg pytest pkg/llms_from_scratch/tests/test_kimi_k27_mini.py -v
```

### Autonomous training experiments

An agent can iterate on hyperparameters and architecture by itself: fixed time-budget training runs, one git branch per experiment, and keep or discard on `val_loss`. See [`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md) and the `autoresearch` skill under `.claude/skills/`. It works for any preset, `av_xxs` through `av_l`.

---

## Repository layout

```
scamlens/                         ScamLens System One (own README, model card, tests)
  scamlens/                       package: data pipeline, baselines, pretraining and decision fine-tune drivers
  paper/                          arXiv paper source and build script
  docs/  specs/  tests/           design record, specs, 108 tests
pkg/llms_from_scratch/            Aviskaar model code and tests
ch08_kimi_k27_mini/               Aviskaar training, generation, corpus fetch, guides
docs/
  aviskaar/                       Aviskaar specs, plan, cost estimate, brochure
  AUTORESEARCH.md                 autonomous experiment protocol
```

## Data and checkpoints

Large artifacts are kept out of git:
- **Aviskaar:** corpora (`ch08_kimi_k27_mini/data/*.txt`) are hundreds of MB and can be rebuilt with `fetch_corpus.py`. Checkpoints (`ch08_kimi_k27_mini/checkpoints/*.pt`) are several GB each, beyond GitHub's 100MB file limit.
- **ScamLens:** datasets, checkpoints and run outputs live outside the repo. The released weights are on [Hugging Face](https://huggingface.co/aviskaar-lab/scamlens-system-one-42m).

## License

MIT, see [`LICENSE`](LICENSE). This covers the code and documents in this repository. The ScamLens model weights on Hugging Face are also MIT; each third-party dataset keeps its own licence.
