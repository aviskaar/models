# Run ledger

| Date | Machine | What | Result |
|------|---------|------|--------|
| 2026-12-18 | M5 Pro | `cyber.exclude` (PurpleLlama `ecde23d`, SEC-bench eval+cve+oss as served that day) | 153 AutoPatch cases read; 73 projects, 200 CVEs, 409 commits excluded |
| 2026-12-18 | M5 Pro | Qwen4 chat template with the fine-tune script (tokenizer files only) | prompt is a prefix of the full row, single and multi-turn |
| 2026-12-18 | M5 Pro, emulated x86 | Task 5 gate | SEC-bench njs 3/3; AutoPatchBench blocked: LLDB cannot debug under emulation |
| 2026-12-18 | M5 Pro | `gate_train.sh` rehearsal with Qwen3-0.6B-4bit (not the gate) | 50 steps, peak 6.3 GB, adapter served |

SEC-bench dataset revision when the exclusion list was built: `11422e774857272b8f5460c699dca7a64046308b`.
