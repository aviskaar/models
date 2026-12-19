# Vulnerability-patching model (second Aviskaar model)

Status: approved, 2026-12-18.

## Intent

A model that fixes real security vulnerabilities, runs locally, and proves it with
established benchmarks and a real run anyone can repeat.

## Goals

- Beat plain Qwen4-35B-A3B and the best existing Qwen4 cyber model tested, on the headline metric below.
- Publish per-case results, patches, run configuration and compute ledger.
- Show real patches to real vulnerabilities, each replayable.

## Non-goals

- Offensive use: no exploit generation target, no refusal removal (no abliterated base).
- Languages other than C and C++ in v1.
- Finding new bugs in live projects. That is a later step, with a person approving every report.
- Reinforcement learning. v1 is LoRA supervised fine-tuning (SFT).
- Running on a phone. A 35B model is outside ADR 0155's on-device track, so its "model #2"
  proof rule neither applies to nor is satisfied by this model.

Anti-goal: a higher score that comes from leaked test cases or from patches that only silence the crash.

## Approaches

| Approach | Gain | Cost |
|---|---|---|
| **A. Established benchmarks (chosen)** | Recognised and comparable | Public bugs may be in the base model's training data |
| B. Own benchmark from new vulnerabilities | Less contamination | Slow, few cases, no track record |
| C. Both | Both | More work |

Contamination under A affects base and tuned models alike, so report gains relative to
the base and do not claim absolute ability on unseen code.

## Benchmarks

| | AutoPatchBench (headline) | SEC-bench (secondary) |
|---|---|---|
| Size | 136 cases (lite 113, samples 20) | `eval` 300, `cve` 200, `oss` 100 rows |
| A pass means | Survives extended fuzzing and differential debugging against the reference fix | Patch applies, builds, original PoC exits cleanly, no sanitizer report, no timeout (strict mode) |
| Runner | Podman, Linux | Docker, prebuilt x86_64 images; >200 GB disk recommended |
| Model interface | Its own `AutoPatchAgent`; takes a local server as `OPENAI::name::key::base_url` | Agent harness (SWE-agent, OpenHands, Aider, smolagents) |

AutoPatchBench fuzzes each patched build for up to 600 s, so a full 136-case run can take
about 23 hours of fuzzing alone if run one at a time.

Neither is known to run the project's own test suite: the 20 SEC-bench scripts sampled
run none, and AutoPatchBench's documentation lists none. Do not claim "tests pass".

- Headline: AutoPatchBench full set, `shr_correct_patches`. Also report `shr_passing_fuzzing`.
- SEC-bench: `eval` split, patch task, strict mode, one harness (my call: smolagents,
  SEC-bench's own extension). Compare with published numbers only if step cap and settings match.
- Fix sets, harness, step cap, sampling settings and number of runs before the first score.
  Compare models case by case (paired), and report run-to-run spread.

## The real run

Pick patched cases from the benchmark runs and publish, for each: the crash before,
the model's diff, the clean result after, and the one command that replays it.
Include failures and the total pass rate, so examples are not cherry-picked.

## Models

- Base: `mlx-community/Qwen4-35B-A3B-4bit-text` (Apache 2.0, about 31 GB). Needs `mlx-lm`
  from pull request 2140, pinned to a commit. 3 December 2026 release.
- Baselines: the base, then one existing cyber fine-tune (`Birdlex/...CyberSec-Agent-v1-MLX-4bit`,
  after checking its card, base and licence).
- Fallback if Qwen4 cannot be trained on 64 GB: Qwen3.5-4B (full weights already on the M5 Pro).

## Training data

- Exclude every project that appears in any AutoPatchBench set or SEC-bench split, plus
  their CVE IDs and fix commits. AutoPatchBench is built from ARVO, so ARVO needs this filter most.
- Check the licence of each source against an MIT release before using it.
- Format: the chat template and the message format of AutoPatchBench's agent. SEC-bench's
  harness uses a different one that the model is not trained on; read its score with that in mind.
- Any model used to generate training traces must permit training on its output. Default:
  generate them with the base model on training cases and keep only patches that pass the checks.
- Validation split by project, never a copy of training rows.
- Source selection is open: it is the first research task of the plan.

## Zorp changes

- `zorp-web/src/train.rs` builds fine-tune data only from the work log. Accept an external dataset file.
- `zorp-train/python/mlx_finetune.py`: apply the chat template, take a real validation file,
  run on the pinned `mlx-lm`, and record its version.
- Training environment needs `mlx-lm` installed.

## Machines

| Machine | Role |
|---|---|
| M4 Pro 64 GB | Training |
| M5 Pro 48 GB | Model serving for evaluation |
| M4 16 GB | Data preparation |
| x86 check machine | Benchmark containers |

Where the x86 containers run is open (below). Model-written patches execute only inside
containers that hold no secrets.

## Order of work

1. 50-step LoRA test on the 64 GB Mac. Decides Qwen4 or fallback.
2. On the 64 GB Mac, start OrbStack and try one case under x86 emulation: the unpatched build
   must crash with a sanitizer report and the reference patch must run clean. If it does not,
   quote a rented x86 Linux VM and get approval before creating it.
3. Score base and existing cyber model. Freeze these numbers.
4. Build and filter training data.
5. Train, score, publish. If it does not beat the baselines, publish the results and
   do not release the model.

## Owner decisions (2026-12-18)

1. This is a desktop model. It is not ADR 0155's "model #2"; the on-device model #2 stays pending.
2. Change the RL Studio rule: a new ADR amending 0143 allows an external dataset file of
   human-written or check-passing fixes. The model still never grades itself.

## Left to the builder

Code layout (suggested: `models/cyber/`), LoRA settings, data pipeline details, report format.
