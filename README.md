<div align="center">

<img src="docs/assets/aviskaar-logo.svg" alt="Aviskaar logo" width="112">

# Aviskaar Models

### Small models, trained from scratch, on hardware you own.

**Frontier labs rent you models by the token. We build small ones you can own outright: tokenizer, weights and training recipe, all MIT.**

Each model here is pretrained from scratch on a single machine, measured honestly,
and released with the code, the paper and the full compute ledger behind it.
The one exception to from-scratch is [Kavach](#kavach), our cyber model,, which fine-tunes an open base model.

*Own the weights. Own the recipe.*

**3 model projects** · **1 released model on Hugging Face** · **119 tests** · **MIT licensed, end to end**

<br/>

[![License](https://img.shields.io/badge/license-MIT-0666ff?style=flat-square)](LICENSE)
[![Stars](https://img.shields.io/github/stars/aviskaar/models?style=flat-square&logo=github)](https://github.com/aviskaar/models/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/aviskaar/models?style=flat-square)](https://github.com/aviskaar/models/commits/main)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ScamLens%2042M-ffcc4d?style=flat-square)](https://huggingface.co/aviskaar-lab/scamlens-system-one-42m)
[![Paper](https://img.shields.io/badge/paper-arXiv%20(in%20moderation)-b31b1b?style=flat-square)](scamlens/paper/)
[![Python](https://img.shields.io/badge/python-3.12-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
[![MLX](https://img.shields.io/badge/MLX-Apple%20Silicon-000000?style=flat-square&logo=apple)](https://github.com/ml-explore/mlx)
[![PyTorch](https://img.shields.io/badge/PyTorch-Aviskaar-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Built with Zorp](https://img.shields.io/badge/built%20with-Zorp%20RL%20Studio-0666ff?style=flat-square)](https://github.com/aviskaar/zorp)
[![Part of Aviskaar](https://img.shields.io/badge/part%20of-Aviskaar-0666ff?style=flat-square)](https://github.com/aviskaar)

**[Download ScamLens on Hugging Face](https://huggingface.co/aviskaar-lab/scamlens-system-one-42m)** · [Paper source](scamlens/paper/) · [Design docs](scamlens/docs/) · [Zorp RL Studio](https://github.com/aviskaar/zorp) · [Contact](../../issues)

</div>

---

<p align="center">
  <a href="#scamlens-system-one"><b>ScamLens</b></a> ·
  <a href="#aviskaar"><b>Aviskaar</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#citation"><b>Cite</b></a>
</p>

> **New: ScamLens System One is released.** A 42.2M-parameter scam detector for English, Hindi and Hinglish,
> pretrained from scratch in 18 hours on one Mac mini. [Weights](https://huggingface.co/aviskaar-lab/scamlens-system-one-42m) ·
> [Code](scamlens/) · [Paper](scamlens/paper/)

> **In progress: we are working on Kavach, a cyber model** that fixes security vulnerabilities in any codebase and runs locally.
> [Details](#kavach)

## Contents

[The models](#the-models) ·
[ScamLens System One](#scamlens-system-one) ·
[Aviskaar](#aviskaar) ·
[Kavach](#kavach) ·
[Why small and from scratch](#why-small-and-from-scratch) ·
[Quick start](#quick-start) ·
[Repository layout](#repository-layout) ·
[Development](#development) ·
[Status and roadmap](#status-and-roadmap) ·
[Citation](#citation) ·
[Contributing](#contributing) ·
[Star history](#star-history) ·
[License](#license)

## The models

| Model | Task | Size | Trained on | Status | Get it |
|---|---|---|---|---|---|
| **ScamLens System One** | Scam vs. safe, for Indian SMS and chat (English, Hindi, Hinglish) | 42.2M | 1 × Mac mini M4 Pro, 18 h | **Released** | [🤗 Weights](https://huggingface.co/aviskaar-lab/scamlens-system-one-42m) · [code](scamlens/) |
| **Aviskaar XXS to L** | Code generation, Kimi-K2.7-Code architecture at small scale | 0.3B to 6.4B | A laptop up to one rented GPU | In development | [code](pkg/llms_from_scratch/) · [spec](docs/aviskaar/KIMI-K2.7-MINI-SPEC.md) |
| **Kavach** | Fixing security vulnerabilities in any codebase (C and C++ first) | LoRA fine-tune of Qwen4-35B-A3B | Not yet trained | In development | [code](cyber/) · [design](docs/superpowers/specs/2026-12-18-cyber-patch-model-design.md) |

## ScamLens System One

<img src="docs/assets/scamlens-benchmarks.png" alt="ScamLens benchmark results: macro F1 and false-alarm rate for the 18.9M and 42.2M from-scratch models, the 12-model ensemble and mmBERT-small" width="100%">

ScamLens returns the probability that a text message is a scam. We trained the tokenizer, the decoder and the
decision head from scratch with [Zorp RL Studio](https://github.com/aviskaar/zorp), on one Apple M4 Pro
Mac mini, using only data whose licences allow commercial use.

| | |
|---|---|
| **Macro F1** | **0.978 ± 0.003** (3 seeds) |
| **False alarms** | **2.1% ± 0.2** single model · **0.85%** 12-model ensemble |
| **Latency** | **3.6 ms** p95 per message |
| **Parameters** | 42.2M, a third of mmBERT-small (141M), which scores 0.985 / 1.3% |
| **Pretraining** | 1.0B tokens of English, Hindi and romanised Hindi, 18 hours |
| **Whole project** | 134 logged sessions, 33.7 hours of compute, one machine |

**What's released:**
- **Model:** [aviskaar-lab/scamlens-system-one-42m](https://huggingface.co/aviskaar-lab/scamlens-system-one-42m) has the base model, three fine-tuned seeds, the 12-model ensemble, the tokenizer and a self-contained MLX loader.
- **Paper:** *ScamLens System One: Pretraining a 42M-Parameter Scam-Message Detector for English, Hindi and Hinglish from Scratch on a Single Mac.* It is in arXiv moderation; the source is in [`scamlens/paper/`](scamlens/paper/).
- **Code:** [`scamlens/`](scamlens/) has the data pipeline, the BharatScamBench builder, training drivers, calibration and evaluation, with 108 tests.
- **Design record:** [`scamlens/docs/`](scamlens/docs/) has the spec, option analysis, ten-day plan and annotation workflow.
- **Framework fixes:** the pretraining bugs we found and fixed in Zorp are in [aviskaar/zorp#383](https://github.com/aviskaar/zorp/pull/383).

> [!WARNING]
> All metrics use labels from the source datasets, not yet verified by people. Human adjudication of the
> holdout is in progress. See the [model card](https://huggingface.co/aviskaar-lab/scamlens-system-one-42m)
> and the paper's limitations section.

## Aviskaar

Aviskaar (आविष्कार, "invention" or "discovery") is a family of small code models. It reimplements the architecture of Kimi-K2.7-Code, a 230B frontier model:
- QLoRA-decomposed / multi-head latent attention;
- YaRN-scaled RoPE;
- sigmoid-routed sparse MoE with a shared expert.

The point is a scale you can train from scratch on a single rented GPU or a 48GB+ Mac.

| Variant | Total params | Active params | Target hardware |
|---|---|---|---|
| Aviskaar-XXS | 0.29B | 0.11B | Any laptop CPU/GPU |
| Aviskaar-XS | 1.34B | 0.32B | One 48 to 64GB unified-memory machine (Apple Silicon) |
| Aviskaar-S | 3.74B | 0.93B | Rented 24GB+ GPU (offloaded optimizer) or 80GB-class GPU |
| Aviskaar-M | 4.80B | 1.09B | Rented 80GB-class GPU |
| Aviskaar-L | 6.41B | 1.53B | Rented 80GB-class GPU |

Start with the [brochure](docs/aviskaar/AVISKAAR-MODELS-BROCHURE.md) for the rationale. Then:
- the [architecture spec](docs/aviskaar/KIMI-K2.7-MINI-SPEC.md);
- the [cost and hardware estimate](docs/aviskaar/KIMI-K2.7-MINI-COST-ESTIMATE.md), including why 128K+ context needs an attention-kernel change first, not just a bigger GPU.

## Kavach

Kavach (कवच, "armour") is the cyber model we are working on. The goal is to patch real security
vulnerabilities in any codebase, running locally. The first version starts with C and C++, evaluated on
AutoPatchBench and SEC-bench; other languages come after.

It is a LoRA fine-tune of Qwen4-35B-A3B, not a from-scratch model, and it is for defence: exploit generation
is not a goal. There are no released weights or benchmark results yet. Follow the work in [`cyber/`](cyber/).

## Why small and from scratch

**Most teams rent intelligence they could own.** A frontier API is easy to start with, but it is metered by the
token, every call sends data out of the building, and one vendor sets the price and the limits.

**Narrow tasks don't need big models.** Classification, routing and extraction run well on models small enough
to train on hardware you already have. ScamLens comes within 0.7 macro-F1 points of a 141M encoder that
saw 3,000 times more pretraining data, at a third of the parameters and a third of the latency.

**From scratch means no licence strings.** Borrowed backbones bring their pretraining licences with them.
A model whose tokenizer, corpus and weights are all yours can ship under MIT, run on device, and be
audited end to end.

**And the recipe matters as much as the weights.** Every project here ships its compute ledger, its
failure modes and the fixes we made to the training framework, so the next team spends days, not weeks.

## Quick start

### ScamLens (Apple Silicon, Python 3.10+)

```bash
pip install mlx tokenizers huggingface_hub
hf download aviskaar-lab/scamlens-system-one-42m --local-dir scamlens-model && cd scamlens-model
python scamlens_mlx.py "Dear customer, your KYC has expired. Update at http://bit.ly/x or your account will be blocked."
# {"p_scam": 0.99..., "verdict": "scam", ...}
```

To work on the ScamLens code itself, set up the project and run its tests:

```bash
cd scamlens
python3.12 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
export SCAMLENS_DATA_ROOT=/path/to/scamlens-data   # datasets and checkpoints live outside git
pytest -q
```

### Aviskaar (PyTorch, Python 3.12)

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # torch has no 3.13/3.14 wheels yet
pip install -r requirements.txt

cd ch08_kimi_k27_mini/data && python fetch_corpus.py --target-mb 100 --out corpus.txt && cd ..
mkdir -p checkpoints
PYTHONPATH=../pkg python 01_train_kimi_mini.py --variant av_xxs --data-path data/corpus.txt \
  --context-length 1024 --batch-size 8 --max-steps 1000 --save-path checkpoints/aviskaar_xxs.pt
PYTHONPATH=../pkg python 02_generate.py --checkpoint checkpoints/aviskaar_xxs.pt --prompt "def "
```

The full walkthroughs are [`TRAIN-AVISKAAR-XXS.md`](ch08_kimi_k27_mini/TRAIN-AVISKAAR-XXS.md) and [`TRAIN-ON-64GB-MAC.md`](ch08_kimi_k27_mini/TRAIN-ON-64GB-MAC.md). An agent can also run training experiments autonomously: fixed time budgets, one branch per experiment, and keep or discard on `val_loss`. See [`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md).

## Repository layout

```
scamlens/                          ScamLens System One (own README, model card, tests)
  scamlens/                        data pipeline, baselines, Zorp pretraining and decision fine-tune drivers
  paper/                           arXiv paper source and build script
  docs/  specs/  tests/            design record, specs, 108 tests
pkg/llms_from_scratch/             Aviskaar model (single self-contained file) and tests
ch08_kimi_k27_mini/                Aviskaar training, generation, corpus fetch, guides
docs/
  aviskaar/                        Aviskaar specs, plan, cost estimate, brochure
  AUTORESEARCH.md                  autonomous experiment protocol
  assets/                          logo and figures
```

Large artifacts stay out of git:
- **ScamLens:** datasets and checkpoints live under `SCAMLENS_DATA_ROOT`; the released weights are on Hugging Face.
- **Aviskaar:** corpora can be rebuilt with `fetch_corpus.py`. Checkpoints are several GB each, beyond GitHub's 100MB file limit.

## Development

```bash
# ScamLens: 108 tests
cd scamlens && pytest -q

# Aviskaar: 11 tests
PYTHONPATH=pkg pytest pkg/llms_from_scratch/tests/test_kimi_k27_mini.py -v
```

Changes land through pull requests to `main`. Keep large files out of git and record every training run in
the project's run ledger.

## Status and roadmap

| | Status |
|---|---|
| ScamLens 42.2M: weights, paper, code | ✅ Released |
| ScamLens human-verified holdout (adjudication round) | 🔄 In progress |
| BharatScamBench public release | ⏳ After human review |
| ScamLens retrain on corrected training labels | ⏳ Planned |
| Aviskaar presets XXS to L: architecture, training loop, tests | ✅ Built |
| Aviskaar long-context (128K+) attention kernel | ⏳ Planned |
| Aviskaar released checkpoints | ⏳ Planned |
| Kavach v1: vulnerability patching, C and C++ | 🔄 In progress |
| Kavach beyond C and C++ | ⏳ Planned |

## Citation

```bibtex
@misc{rao2026scamlens,
  title  = {ScamLens System One: Pretraining a 42M-Parameter Scam-Message Detector
            for English, Hindi and Hinglish from Scratch on a Single Mac},
  author = {Rao, Aditya Karnam Gururaj and Jaggi, Arjun},
  year   = {2026},
  note   = {arXiv preprint, in moderation}
}
```

## Contributing

Issues and pull requests are welcome. The best contributions for ScamLens are real legitimate Hindi and
Hinglish messages (with consent and PII removed) and corrected labels. Open an issue first for anything large.

## Star history

[![Star History Chart](https://api.star-history.com/svg?repos=aviskaar/models&type=Date)](https://star-history.com/#aviskaar/models&Date)

## License

MIT, see [`LICENSE`](LICENSE). This covers the code and documents in this repository. The ScamLens weights on
Hugging Face are also MIT. Third-party datasets keep their own licences.

<div align="center">
<sub>Part of <a href="https://github.com/aviskaar">Aviskaar</a> · built with <a href="https://github.com/aviskaar/zorp">Zorp RL Studio</a></sub>
</div>
