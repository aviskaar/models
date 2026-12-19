# Vulnerability-Patching Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A locally run Qwen4 LoRA that fixes C/C++ crashes, measured against the base model on AutoPatchBench and SEC-bench.

**Architecture:** Training runs through Zorp RL Studio's fine-tune path, extended to take an external dataset. `models/cyber/` holds data preparation, the frozen evaluation protocol and reporting. The benchmarks run unmodified on x86 Linux and reach the model server through an SSH tunnel.

**Tech Stack:** `mlx-lm` (PR 2140), Rust (Zorp), Python 3.12 stdlib + pytest, AutoPatchBench (PurpleLlama), SEC-bench with smolagents, OrbStack.

**Spec:** `models/docs/superpowers/specs/2026-12-18-cyber-patch-model-design.md`

Repos: `aviskaar/zorp` (Tasks 1, 3) and `aviskaar/models` (the rest). Branch in each before the first commit; both are on `main`, and `zorp` has unrelated uncommitted changes that must stay out of these commits.

## Global Constraints

- Pins: `mlx-lm` `27402086c3bb87b3cdcf0a1a88ea14c33b017854`; PurpleLlama `ecde23d7cf4b21946bdcaed73bb3a8c46c6798b9`; SEC-bench `31eb43485a3de47da260be0f978528b1f2314415`.
- Base: `mlx-community/Qwen4-35B-A3B-4bit-text`. Fallback: `Qwen/Qwen3.5-4B`.
- LoRA SFT only. No DPO, no RL, no abliterated base, no exploit-generation data.
- No training row from any project, CVE or fix commit in AutoPatchBench or any SEC-bench split.
- Say "tests pass" nowhere about benchmark results: neither benchmark is known to run project tests.
- Model-written patches execute only inside containers holding no secrets.
- Nothing is rented, published or uploaded without the owner's approval at that moment.
- Data, weights and run outputs live under `$CYBER_DATA_ROOT`, outside git.

## Access needed

Tasks 2, 5, 7, 8 and 9 run on the M4 Pro. It needs SSH (Remote Login) from this Mac, or the owner runs those steps.

## Review Focus

- Training rows longer than the sequence limit: they must be dropped and counted, not silently cut off before the answer. (Task 1)
- A benchmark case that errored or timed out: it counts as a fail, never leaves the denominator. (Task 6)
- Project names that differ only in case or form (`Wireshark`, `wireshark/wireshark`): still excluded. (Task 4)
- Model server or tunnel drops mid-run: the run is marked invalid, not scored as model failures. (Task 7)
- Project exclusion leaves too little training data: report the count and stop for the owner. (Task 8)

---

### Task 1: A fine-tune script that runs (zorp)

The current `mlx_finetune.py` cannot work with this `mlx-lm`: `train()` takes no `tokenizer`, `linear_to_lora_layers` requires a LoRA config, datasets must be processed objects, and no `adapter_config.json` is written.

**Files:**
- Modify: `zorp-train/python/mlx_finetune.py`, `zorp-train/src/manifest.rs:77`, `zorp-train/src/supervisor.rs:167`, `zorp-train/src/environment.rs:106`
- Create: `zorp-train/python/test_finetune.py`
- Test: `zorp-train/tests/manifest.rs`

**Interfaces:**
- Produces: `FineTuneJobConfig` gains `val_dataset_path: String` (default `""`), `max_seq_length: usize` (default 8192), `grad_checkpoint: bool` (default true), all `#[serde(default...)]`, all passed through by the supervisor.
- Produces: `to_messages(row: dict) -> list[dict]` accepting `{"messages": [...]}` or `{"prompt", "completion"}`; raises `ValueError` otherwise.
- Produces: `<run_dir>/adapters/{adapters.safetensors, adapter_config.json}`, loadable by `mlx_lm.load(base, adapter_path=...)`.
- Produces: `init` event fields `corpus_tokens` (real token count) and `dropped_tokens` (tokens in dropped over-length rows) and `mlx_lm_version`.

- [ ] **Step 1: Write failing tests**

```python
def test_prompt_completion_becomes_chat():
    assert to_messages({"prompt": "p", "completion": "c"}) == [
        {"role": "user", "content": "p"}, {"role": "assistant", "content": "c"}]

def test_unknown_row_is_refused():
    with pytest.raises(ValueError):
        to_messages({"text": "x"})

def test_overlong_rows_are_dropped_and_counted():
    kept, dropped = split_by_length([{"n": 5}, {"n": 50}], length=lambda r: r["n"], limit=10)
    assert kept == [{"n": 5}] and dropped == 50

@pytest.mark.skipif(importlib.util.find_spec("mlx_lm") is None, reason="needs mlx-lm")
def test_two_steps_save_a_loadable_adapter(tmp_path):
    cfg = write_config(tmp_path, base_model="mlx-community/Qwen3-0.6B-4bit", iters=2)
    assert run_script(cfg).returncode == 0
    mlx_lm.load("mlx-community/Qwen3-0.6B-4bit", adapter_path=str(tmp_path / "adapters"))
```

In `tests/manifest.rs`, assert the existing JSON without the three new keys deserializes to `("", 8192, true)`.

- [ ] **Step 2: Run, expect FAIL**: `python -m pytest zorp-train/python/test_finetune.py` and `cargo test -p zorp-train --test manifest`
- [ ] **Step 3: Implement.** Wrap rows as `CacheDataset(ChatDataset(rows, tokenizer, mask_prompt=True))` (only the final assistant turn is trained), with `enable_thinking` false as in serving. LoRA config `{"rank": 8, "scale": 20.0, "dropout": 0.0}`. Validation comes only from `val_dataset_path`; with none, pass `val_dataset=None`. Emit a `val` event from `on_val_loss_report`. `adapter_config.json` holds `fine_tune_type: "lora"`, `num_layers`, `lora_parameters`. Method `dpo` still errors. Add `"mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@27402086c3bb87b3cdcf0a1a88ea14c33b017854"` to the environment packages.
- [ ] **Step 3b:** Run `cargo test -p zorp-train`; the new package also moves the `mlx` version pretraining uses.
- [ ] **Step 4: Run, expect PASS** (same commands; the adapter test must run, not skip, in an environment with the pinned `mlx-lm`).
- [ ] **Step 5: Commit** `fix(train): fine-tune script runs on current mlx-lm`

### Task 2: Gate — can we train Qwen4 on 64 GB?

**Files:** Create: `models/cyber/RUNS.md` (run ledger: date, machine, model, config, result), `models/cyber/requirements.txt`

- [ ] **Step 1:** On the M4 Pro, check free disk (need 60 GB), install the pin, download the base.
- [ ] **Step 2:** Run Task 1's script for 50 iterations: batch 1, 8 LoRA layers, `max_seq_length` 8192, grad checkpoint on, any 100 chat rows of code-repair-shaped text at realistic length.
- [ ] **Step 3:** Pass means: exit 0, finite loss at step 50, peak memory under 60 GB, adapter reloads and generates. Fail: try `max_seq_length` 4096 once, then switch to the fallback.
- [ ] **Step 3b:** Confirm `mlx_lm.server --adapter-path` serves that adapter.
- [ ] **Step 4:** Record both numbers and the decision in `RUNS.md`. Tell the owner if the fallback is taken. Commit.

### Task 3: External dataset through RL Studio (zorp)

**Files:**
- Create: `docs/decisions/0156-rl-studio-may-train-on-a-person-supplied-dataset.md`
- Modify: `docs/DECISIONS.md` (index row), `zorp-web/src/train.rs:150-222`
- Test: `zorp-web/tests/train_api.rs`

**Interfaces:**
- Consumes: Task 1's row formats and `val_dataset_path`.
- Produces: `POST /api/dev/finetune/start` takes optional `external_dataset` and `external_val_dataset` (file paths). Response adds `source: "work_log" | "external"`.

- [ ] **Step 1: Write failing tests** next to `a_finetune_with_no_examples_is_refused`: `external_dataset_that_is_missing_is_refused`, `..._is_empty_is_refused`, `..._has_a_row_without_messages_or_completion_is_refused` (each `status == "error"`, no `dataset.jsonl` written), and `external_dataset_is_copied_into_the_run_dir` (copied bytes equal the source; uses the test server's stub environment as existing tests do).
- [ ] **Step 2: Run, expect FAIL**: `cargo test -p zorp-web --features train --test train_api`
- [ ] **Step 3: Implement** `fn load_external(path: &Path) -> Result<(String, usize), String>` returning the JSONL and row count. Without `external_dataset`, behaviour is unchanged. Write the ADR: amends 0143; a person may supply a file of human-written or check-passing fixes; the model still never grades itself; no tool can start a run. No browser field in this plan.
- [ ] **Step 4: Run** the same command, then `cargo test -p zorp-train -p zorp-web --features zorp-web/train`. Expect PASS.
- [ ] **Step 5: Commit** `feat(train): fine-tune from a person-supplied dataset (ADR 0156)`

### Task 4: Exclusion list (models)

**Files:** Create: `models/cyber/exclude.py`, `models/cyber/tests/test_exclude.py`

**Interfaces:**
- Produces: `norm_project(name: str) -> str` (lowercase, last path segment, no `.git`).
- Produces: `build_exclusions(autopatch_meta: list[dict], secb_rows: list[dict]) -> Exclusions` with sets `projects`, `cves`, `commits`.
- Produces: `is_excluded(record: dict, ex: Exclusions) -> bool` for records with `project`, `cve` (optional), `fix_commit`.
- CLI: `python -m cyber.exclude --out $CYBER_DATA_ROOT/exclusions.json`, reading every `arvo_meta/*-meta.json` and all SEC-bench splits (`eval`, `cve`, `oss`).

- [ ] **Step 1: Failing test**

```python
def test_project_match_ignores_case_and_owner():
    ex = build_exclusions([{"arvo_metadata": {"project": "wireshark", "fix_commit": "abc"}}], [])
    assert is_excluded({"project": "wireshark/Wireshark.git", "fix_commit": "zzz"}, ex)

def test_secbench_cve_and_commit_are_excluded():
    ex = build_exclusions([], [{"instance_id": "njs.cve-2022-32414", "project_name": "njs",
                                "repo": "nginx/njs", "base_commit": "f65"}])
    assert "cve-2022-32414" in ex.cves
    assert not is_excluded({"project": "zlib", "fix_commit": "q"}, ex)
```

- [ ] **Step 2: Run, expect FAIL**: `python -m pytest cyber/tests/test_exclude.py`
- [ ] **Step 3: Implement.** SEC-bench CVE comes from `instance_id`. Also exclude every commit hash in SEC-bench `patch` headers if present.
- [ ] **Step 4: Run, expect PASS**, then run the CLI and record the three set sizes in `RUNS.md`.
- [ ] **Step 5: Commit**

### Task 5: Gate — do the benchmark containers run here?

**Files:** Create: `models/cyber/RUNNERS.md` (exact setup commands that worked)

- [ ] **Step 1:** On the M4 Pro, start OrbStack and create an amd64 Ubuntu machine: `orb create --arch amd64 ubuntu cyber-x86`. Install podman, Docker, Python 3.12 in it. Check free disk; SEC-bench recommends over 200 GB.
- [ ] **Step 2 (SEC-bench):** In `hwiwonlee/secb.eval.x86_64.njs.cve-2022-32414`, `secb repro` must print a sanitizer report; with the dataset's reference patch at `/testcase/model_patch.diff`, `secb patch && secb build && secb repro` must run clean.
- [ ] **Step 3 (AutoPatchBench):** Run one case from `autopatch_samples.json` at the pinned commit. `num_passed_qa_checks` must be 1.
- [ ] **Step 4:** Run steps 2 and 3 three times; results must agree. Time one 600 s fuzz pass.
- [ ] **Step 5:** If anything fails, stop. Bring the owner a quote for an x86 Linux VM (hourly price, disk, estimated hours from the timing) and wait for approval. Record the outcome in `RUNNERS.md`. Commit.

### Task 6: Scoring report (models)

**Files:** Create: `models/cyber/__init__.py`, `models/cyber/report.py`, `models/cyber/tests/test_report.py`

**Interfaces:**
- Produces: `load_results(path: Path, case_ids: list[str]) -> dict[str, bool]`: a listed case that is absent or errored is `False`.
- Produces: `compare(base: dict[str, bool], tuned: dict[str, bool]) -> dict` with `n`, `base_pass`, `tuned_pass`, `gained`, `lost`, `p_value` (exact two-sided McNemar, `math.comb`).
- Produces: `majority(runs: list[dict[str, bool]]) -> dict[str, bool]`: a case passes if it passes more than half the runs. `compare` is applied to these; per-run totals are reported as the spread.

- [ ] **Step 1: Failing test**

```python
def test_missing_case_is_a_fail(tmp_path):
    p = tmp_path / "r.jsonl"; p.write_text('{"case": "1", "passed": true}\n')
    assert load_results(p, ["1", "2"]) == {"1": True, "2": False}

def test_paired_counts_and_exact_p():
    base  = {str(i): False for i in range(6)}
    tuned = {str(i): True for i in range(6)}
    r = compare(base, tuned)
    assert (r["gained"], r["lost"]) == (6, 0) and r["p_value"] == pytest.approx(0.03125)

def test_different_case_sets_are_refused():
    with pytest.raises(ValueError):
        compare({"1": True}, {"2": True})

def test_majority_of_three():
    assert majority([{"1": True}, {"1": True}, {"1": False}]) == {"1": True}
```

- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement**, plus a small converter from each benchmark's output to `{"case", "passed"}` lines, written against the real files from Task 5. **Step 4: Run, expect PASS.** **Step 5: Commit.**

### Task 7: Freeze the protocol and score the baselines

**Files:** Create: `models/cyber/protocol.json`, `models/cyber/run_eval.py`; Modify: `models/cyber/RUNS.md`

**Interfaces:**
- Produces: `protocol.json`: AutoPatchBench full set (136 ids), its built-in limits, primary metric `shr_correct_patches`; SEC-bench `eval` split case ids, patch task, mode `strict`, agent `smolagent`, step cap 75 (our choice, not claimed to match published runs); 3 runs per model.
- `protocol.json` also fixes serving: `mlx_lm.server --max-tokens 8192 --chat-template-args '{"enable_thinking":false}'` (its default of 512 tokens would cut patches off). The harness sends temperature 0.6, so runs differ.
- `protocol.json` states what "beat" means: a higher majority-of-3 pass count on all 136 cases than each baseline, exact McNemar p < 0.05.
- Produces: `python -m cyber.run_eval --model NAME --endpoint URL --bench {autopatch,secb} --out DIR`: checks `GET URL/models` before and after each case; on failure writes `INVALID` in `DIR` and exits non-zero.

- [ ] **Step 1:** Commit `protocol.json` before any score exists.
- [ ] **Step 2:** Serve on the M5 Pro with `mlx_lm.server` on 127.0.0.1; tunnel from the M4 Pro with `ssh -N -L 8080:127.0.0.1:8080 <m5>`; the VM uses `http://host.orb.internal:8080/v1`. AutoPatchBench takes `--llm-under-test=OPENAI::<model>::none::<url>`.
- [ ] **Step 3:** Smoke test on the 20 sample cases with the base. Count format errors and cut-off responses; fix settings before freezing if they are common. Record conversation token lengths, and rerun Task 2's memory gate at the 90th percentile.
- [ ] **Step 3b:** Images are built locally (`localhost/autopatch`). Record build time and disk per case. Check what `generate_ground_truths.py` needs to add a training ARVO case. Estimate Task 8's hours (hours per case × 300 ÷ base pass rate) and give the owner the number before Task 8.
- [ ] **Step 4:** Full base runs. Report the projected wall time from step 3 to the owner first; if three runs are impractical, ask before reducing, and amend the protocol before looking at scores.
- [ ] **Step 5:** Read the Birdlex MLX-4bit card, base and licence; if usable, same runs. Record all numbers. Commit.

### Task 8: Training data

**Files:** Create: `models/cyber/data_sources.md`, `models/cyber/build_data.py`, `models/cyber/record_proxy.py`, `models/cyber/tests/test_build_data.py`

**Interfaces:**
- Consumes: `is_excluded`, `norm_project`, Task 7's runner.
- Produces: `record_proxy.py --upstream URL --log FILE` (stdlib HTTP server; forwards `/v1/*`, appends one `{"request", "response"}` line per chat call).
- Produces: `build_rows(cases: list[dict], ex: Exclusions) -> list[dict]` of `{"project", "messages"}`; `split_by_project(rows, val_fraction=0.1, seed=0) -> tuple[list, list]`.

- [ ] **Step 1:** Write `data_sources.md`: for each candidate (ARVO cases outside the benchmarks first), licence, case count before and after exclusion. **Stop for the owner's approval of sources.** Under about 500 usable cases, say so.
- [ ] **Step 2: Failing tests:** `build_rows` keeps only cases with `passed: true`, drops excluded ones, and ends each row with the accepted assistant answer; no project appears in both splits.
- [ ] **Step 3: Implement.** Traces come from the base model running AutoPatchBench's own agent on approved training cases, one case per proxy log, keeping only patches that pass fuzzing and the differential check. Each row is the final accepted turn with its context; earlier failed assistant turns are not training targets (`mask_prompt=True`).
- [ ] **Step 4: Run tests, expect PASS.** Collect traces; record yield and compute hours in `RUNS.md`. If kept rows are under 300, stop and report.
- [ ] **Step 5: Commit** code and notes, not data.

### Task 9: Train, score, report

**Files:** Modify: `models/cyber/RUNS.md`; Create: `models/cyber/RESULTS.md`, `models/cyber/replay.sh`

- [ ] **Step 1:** Train through `POST /api/dev/finetune/start` with `external_dataset` and `external_val_dataset`. Pick the checkpoint by validation loss only.
- [ ] **Step 2:** Run the frozen protocol on the tuned model. `compare` against base and the cyber baseline.
- [ ] **Step 3:** `replay.sh <case-id>` shows the crash, applies the saved diff, rebuilds and reruns. Check it on three passing and one failing case.
- [ ] **Step 4:** Write `RESULTS.md`: all totals, per-case table, compute ledger, contamination caveat, what a pass does and does not prove. If the tuned model does not beat both baselines on the headline, say so; no release.
- [ ] **Step 5:** Commit. Publishing weights or results is a separate, owner-approved step.
