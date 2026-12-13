\begin{titlepage}
\centering
\vspace*{2cm}
{\Huge \textbf{\color{aviorange}Aviskaar}}\\[0.3cm]
{\Large \color{aviblue}Small Code-Focused Language Models, Built From Scratch}\\[1.5cm]
{\large Aviskaar-XXS \quad $\cdot$ \quad Aviskaar-XS \quad $\cdot$ \quad Aviskaar-S \quad $\cdot$ \quad Aviskaar-M \quad $\cdot$ \quad Aviskaar-L}\\[0.5cm]
{\normalsize 0.3B -- 7B parameters, sparse Mixture-of-Experts, trainable on a laptop, a Mac, or a single rented GPU}\\[3cm]
{\small A research and engineering brochure --- architecture, rationale, training economics, and roadmap}\\[0.3cm]
{\small July 2026}
\vfill
\end{titlepage}

\tableofcontents
\newpage

# What "Aviskaar" Means

*Aviskaar* (आविष्कार) is the Hindi/Sanskrit word for **invention** or **discovery**. It's the right
name for what this project actually is: not a product launch, but an open experiment in how much of
a frontier model's architecture survives being scaled down to something one person can train.

The source of that architecture is **Kimi-K2.7-Code** — a 230-billion-parameter, 61-billion-active
Mixture-of-Experts code model from Moonshot AI, trainable only on multi-node clusters. Aviskaar asks
a narrower question: *if you keep every structural idea in that architecture — the QLoRA-decomposed
attention, the YaRN-scaled rotary embeddings, the sigmoid-routed sparse MoE with a shared expert —
but shrink the width, depth, and expert count until it fits on hardware one person actually has,
does it still behave like a real model?* Aviskaar-XXS, Aviskaar-XS, Aviskaar-S, Aviskaar-M, and
Aviskaar-L are the five answers to that question, at increasing scale — from a laptop-CPU wiring
check up to a rented-GPU model with real capacity.

\begin{tcolorbox}[colback=aviorange!8,colframe=aviorange,title=In one sentence]
Aviskaar is a family of five from-scratch, code-focused Mixture-of-Experts language models
(0.3B to 6.4B total parameters) that preserve the full architectural sophistication of a
230B-parameter frontier code model, scaled to fit whatever hardware you actually have --- a
laptop, a single Apple Silicon Mac, or one rented GPU.
\end{tcolorbox}

---

# Why This Exists

Three separate problems in the current LLM landscape motivated this project, and Aviskaar is an
attempt to sit at the intersection of all three:

**1. Frontier architectures are increasingly unreachable to study hands-on.** Papers describe
QLoRA-decomposed ("Multi-Head Latent") attention and sparse MoE routing in the abstract, but almost
no accessible codebase lets you instantiate one, watch it train, and inspect its expert-routing
behavior on your own hardware. Most "from-scratch" LLM education (including the rest of this
`LLMs-from-scratch` repo) stops at dense Transformers or, at most, a small MoE. Aviskaar extends
that lineage to the full modern frontier-MoE recipe: compressed latent KV cache, split
positional/non-positional attention heads, YaRN context extension, and load-balanced expert routing
with a shared expert — the exact ingredients in DeepSeek-V3, Kimi K2, and their descendants.

**2. Code models benefit disproportionately from being ownable.** A hosted 230B-parameter coding
assistant is powerful, but it means your codebase leaves your machine, your fine-tuning data leaves
your control, and your inference cost is someone else's pricing decision. A model you can train,
retrain, and run entirely on hardware you rent or own — even a smaller one — is a fundamentally
different tool for teams with strict data-residency, air-gapped, or cost-sensitivity constraints.

**3. The gap between "toy transformer" and "real pretraining run" is too wide.** Most educational
LLM code trains in minutes on a laptop; real frontier models train for months on thousands of GPUs.
There's very little in between that's both architecturally honest (not a simplified stand-in) and
economically realistic (a few hundred dollars on a rented GPU, not a research lab's budget). Aviskaar
is built to sit exactly in that gap.

---

# What's Inside: The Architecture

All three Aviskaar sizes share one design, differing only in width, depth, and expert count. Every
mechanism below is implemented from scratch in PyTorch — not wrapped from Hugging Face `transformers`
— in `pkg/llms_from_scratch/kimi_k27_mini.py`, following the same code style as the Qwen3 and Llama 3
implementations elsewhere in this repository.

### QLoRA-decomposed attention (Multi-Head Latent Attention)

Instead of a standard full-rank query/key/value projection, Aviskaar compresses queries through a
low-rank bottleneck and compresses keys+values through a *shared* low-rank latent — the same latent
is reused across all attention heads, then decompressed per-head. A separate, much smaller slice of
each head carries the rotary positional signal, while the rest of the head dimension carries no
positional information at all. This is what lets frontier MoE models keep enormous context windows
without an enormous KV cache; Aviskaar implements the identical mechanism at a scale where you can
actually watch it work.

### YaRN-scaled rotary embeddings

Context length is extended past a model's "native" training length using YaRN (Yet another RoPE
extensioN): frequencies are smoothly rescaled between low and high thresholds so the model
generalizes to longer sequences without retraining from scratch at that length. Aviskaar scales this
down proportionally (8K served context from a 1K native length, vs. the full model's 256K from 4K) —
same formula, same code path, smaller numbers.

### Sigmoid-scored sparse Mixture-of-Experts, with a shared expert and load-balancing

Each token is routed to a small subset of experts (6 out of 48–64, depending on size) via a sigmoid
gate rather than the more common softmax, and a separate "shared expert" processes every token
unconditionally — a DeepSeek-V3/Kimi-style design that guards against any single expert becoming a
single point of failure. A Switch-Transformer-style auxiliary load-balancing loss is tracked and
added to the training objective, so the router is actively discouraged from collapsing onto a
handful of favorite experts.

\begin{tcolorbox}[colback=aviblue!8,colframe=aviblue,title=What's simplified vs. the 230B original]
Vocabulary (32K vs. 163K tokens), served context length (8K vs. 256K), and expert count (48--64 vs.
384) are all reduced for trainability. The routing \emph{mechanism}, the attention \emph{mechanism},
and the RoPE-scaling \emph{mechanism} are unchanged --- only their dimensions shrink.
\end{tcolorbox}

---

# The Lineup

Five presets now, spanning three very different training situations: no GPU at all, a single
Apple Silicon machine you already own, and a rented cloud GPU.

| | **Aviskaar-XXS** | **Aviskaar-XS** | **Aviskaar-S** | **Aviskaar-M** | **Aviskaar-L** |
|---|---|---|---|---|---|
| Total parameters | 0.29B | 1.34B | 3.74B | 4.80B | 6.41B |
| Active parameters / token | ~0.11B | ~0.32B | ~0.93B | ~1.09B | ~1.53B |
| Hidden size | 896 | 1,536 | 2,048 | 2,048 | 2,304 |
| Layers | 14 | 18 | 20 | 24 | 26 |
| Routed experts (active per token) | 24 (2) | 40 (4) | 60 (6) | 64 (6) | 56 (6) |
| Who it's for | Wiring-check scale — seconds per step on any laptop CPU or GPU | Train a real model on a single 48-64GB Apple Silicon machine you already own, no rented compute | Fastest rented-GPU iteration; the "does this idea work at real scale" size | The balanced rented-GPU default | Best quality in the family; wants a rented 80GB-class GPU |

All five numbers are *measured*, not estimated — every preset has actually been instantiated,
forward-passed, backward-passed, and trained for real optimizer steps (see Verification, below).

---

# Where Aviskaar Is Headed

**Today**: architecture implemented and unit-tested (19 passing tests covering routing correctness,
expert-starvation avoidance, shared-expert behavior, RoPE correctness, KV-cache compression, and
gradient flow across all five presets); a single-node training script with checkpoint/resume
support; a real, permissively-licensed Python code corpus fetched and filtered from public GitHub
data; and — the milestone that matters most — **Aviskaar-XXS trained on that real corpus for
thousands of real optimizer steps on Apple Silicon**, with validation loss falling continuously the
entire way and generation quality visibly improving from incoherent noise to syntactically valid
Python scaffolding (see Verification, below).

**Near-term envisioned path**:

1. **Fix the two known performance bottlenecks**, both already root-caused, not hypothetical:
   - *MoE expert dispatch*: `MoEFeedForward` loops over experts in Python instead of batching the
     computation — the direct cause of the ~24 tokens/second measured on Apple Silicon for
     Aviskaar-XS. Fixing this speeds up every preset, on every backend.
   - *Attention memory*: `MultiHeadLatentAttention` materializes the full `[seq_len, seq_len]`
     attention matrix instead of using a FlashAttention-style fused kernel. This is fine at the
     short context lengths used so far, but makes long-context training (128K+) impossible on any
     single GPU regardless of budget — see the cost-estimate document's dedicated section on this.
     The fix (`torch.nn.functional.scaled_dot_product_attention`) is well-understood, just not yet
     applied.
2. **Scale up the real training run** — continue past the current real-data checkpoint with a
   larger corpus and more steps (already underway), then repeat the same recipe on Aviskaar-XS/S
   once the dispatch and attention fixes land.
3. **Evaluation on real coding benchmarks** (HumanEval-style completion, repo-level context
   retrieval) to see how far the mini architecture's capability scales relative to its 230B parent.

**Longer-term vision**: Aviskaar is meant to be a living reference — a place to answer questions
like "how does expert-routing collapse behave when you only have 48 experts instead of 384?" or "how
much of YaRN's context-extension quality survives at 1/32nd the parameter count?" with actual
training runs instead of intuition. Every design decision is documented in `KIMI-K2.7-MINI-SPEC.md`
specifically so those questions stay answerable as the project grows.

---

# Verification: This Isn't Just a Spec

Everything described above has been run, not just designed:

- **19 unit tests**, all passing — model instantiation, forward-pass shapes, parameter-budget
  accuracy across all five presets, MoE top-k routing correctness, shared-expert isolation,
  no-expert-starvation over a large synthetic batch, attention output shapes, RoPE
  position-sensitivity, KV-cache compression, RMSNorm numerical stability, and gradient flow on
  backward pass.
- **Early smoke tests** on CPU (Aviskaar-S, 8 steps) and Apple Silicon MPS (Aviskaar-XS, a few steps)
  confirmed the training loop, aux-loss tracking, and checkpointing all work end to end before any
  real data was involved.
- **A real, filtered code corpus** — permissively-licensed (MIT/Apache-2.0/BSD/ISC), deduplicated,
  autogenerated-file-excluded Python sourced from public GitHub data (`codeparrot/codeparrot-clean-valid`,
  same BigCode/CodeParrot lineage as the gated `the-stack-smol` referenced earlier in this document),
  scaled from an initial 15.7MB / 7.1M tokens up to 104.9MB / 47.9M tokens as training progressed.
- **A real, multi-session training run of Aviskaar-XXS on that corpus**, on an Apple M5 Pro / 48GB
  machine via the MPS backend, resumed across multiple sessions using the checkpoint/resume
  mechanism:

\begin{tcolorbox}[colback=aviorange!8,colframe=aviorange,title={Validation loss: every single eval improved, for 3,000+ steps straight}]
\begin{tabular}{rr|rr|rr}
\textbf{Step} & \textbf{val\_loss} & \textbf{Step} & \textbf{val\_loss} & \textbf{Step} & \textbf{val\_loss} \\
\hline
100  & 3.890 & 1100 & 2.840 & 2100 & 2.460 \\
500  & 3.121 & 1500 & 2.631 & 2500 & 2.396 \\
1000 & 2.898 & 1900 & 2.486 & 2900 & 2.355 \\
     &       & 2000 & 2.471 & 3000 & 2.348 \\
\end{tabular}
\\[0.3em]
Monotonic the entire way --- no divergence, no overfitting blowup --- across 24.6M real tokens
seen, with training continuing past this point at the time of writing.
\end{tcolorbox}

- **A qualitative generation check at two points in training** confirms the loss numbers translate
  into real capability gains, not just an abstract metric moving:
  - At 8.19M tokens seen: greedy decoding on \texttt{def} / \texttt{import} collapsed entirely to
    whitespace --- the classic signature of a model that's only learned "the most common token."
  - At 24.6M tokens seen (3x more training): the same greedy prompt produced
    \texttt{def (self, *args):\textbackslash n\ \ \ \ \ \ \ \ return self.args[0]} --- a syntactically
    valid function signature, correct indentation, and a real \texttt{return} statement. Sampled
    generations produced idiomatic constructs like \texttt{def \_\_getitem\_\_(self):} and
    \texttt{if self.x is None:} --- genuinely Python-shaped code, not yet correct or meaningful, but
    a clear, honest step up.
- **A verified save → resume round-trip**, exercised for real across multiple actual training
  sessions (not just a single test): each resume correctly reloaded model weights, optimizer state,
  and the exact step/token counters, continuing the loss curve smoothly rather than restarting it.

\begin{tcolorbox}[colback=aviblue!8,colframe=aviblue,title={Apple Silicon: correct, and good enough to actually use}]
Early measurement on Aviskaar-XS put MPS throughput at \textasciitilde24 tokens/second --- worryingly
slow on paper. In practice, training Aviskaar-XXS (smaller, fewer experts) on real data settled into
roughly 4-8 seconds/step at context length 1024/batch 8 (\textasciitilde1,000-2,000 tokens/second),
comfortably fast enough to run multi-thousand-step sessions overnight. The known bottleneck is still
real --- \texttt{MoEFeedForward} dispatches each expert as a separate Python-level call, which MPS
penalizes more than CUDA does --- but it did not stop a genuinely useful real training run from
happening on a single Apple Silicon machine, with zero rented compute.
\end{tcolorbox}

---

# The Path to a Real Training Run (Cost Summary)

Full hardware-requirement math, per-parameter memory accounting, RunPod GPU pricing, and per-variant
time/cost tables for three token budgets (quick demo, meaningful run, Chinchilla-optimal) live in the
companion document **`KIMI-K2.7-MINI-COST-ESTIMATE.md`** (also available as a PDF). The headline
numbers:

| Variant | GPU | Meaningful run (5B tokens) | Compute-optimal run |
|---|---|---|---|
| Aviskaar-S | A100 80GB | ~83 hours, **~$115** | ~308 hours, ~$428 |
| Aviskaar-M | A100 80GB | ~97 hours, ~$135 | ~423 hours, ~$588 |
| Aviskaar-L | A100 80GB | ~136 hours, ~$189 | ~834 hours, ~$1,159 |

A single consumer 16GB GPU cannot run full-parameter training on any Aviskaar variant — Mixture-of-
Experts optimizer state scales with *total* parameters (every expert needs storage), not the much
smaller *active* parameter count used per token. Renting an 80GB-class GPU for a bounded window is
the practical path, and the training script's checkpoint/resume support means that window doesn't
have to be one uninterrupted session.

\begin{tcolorbox}[colback=aviorange!8,colframe=aviorange,title={Long context (128K/256K): memory-blocked, not cost-blocked}]
None of the numbers above apply once context length gets extreme. At 128K context (the target for
XXS/XS/S), or 256K (matching the real Kimi K2.7's own served length, targeted for M/L), the current
plain-PyTorch attention implementation must materialize a full \texttt{[seq\_len, seq\_len]} score
matrix per layer --- even in the best case (full gradient checkpointing), that's 229 GB to 2.36 TB
depending on preset, which exceeds every single GPU that exists today. This isn't a "rent a bigger
GPU" problem --- it needs a FlashAttention-style memory-efficient attention kernel first (a real code
change, not yet made). Full math in \texttt{KIMI-K2.7-MINI-COST-ESTIMATE.md} \S7.
\end{tcolorbox}

---

# Where the Training Data Comes From

**Update**: the plan below was written before any real corpus existed. It's since been executed —
Aviskaar-XXS is training on real, filtered, permissively-licensed Python right now (see
Verification, above). The section below is kept as the original sourcing rationale; the corpus
actually in use came from `codeparrot/codeparrot-clean-valid` rather than the gated dataset
discussed first, for the reason explained inline.

### Primary source: The Stack v2

**The Stack v2** (BigCode Project / Software Heritage, available on Hugging Face as
`bigcode/the-stack-v2`) is the natural default: hundreds of billions of lines of source code across
600+ languages, sourced from Software Heritage's archive, with permissive-license filtering and
near-duplicate removal already applied by the BigCode team. It's the same lineage of dataset behind
StarCoder2 and is built specifically for training code models from scratch — exactly Aviskaar's
situation.

\begin{tcolorbox}[colback=aviorange!8,colframe=aviorange,title=Volume isn't the constraint]
The Chinchilla-optimal token budgets computed in the cost-estimate document top out around
30.6B tokens (Aviskaar-L). The Stack v2 alone contains trillions of code tokens --- several orders
of magnitude more than any Aviskaar variant needs. The real bottleneck is filtering and
tokenization compute, not availability.
\end{tcolorbox}

### The data mix

A code-focused model still trains better with some natural language mixed in — code comments,
READMEs, Stack Overflow-style Q&A, and API documentation teach the model to connect code to intent,
and a small slice of general text keeps the model from losing basic language ability. As a reference
point, the DSpark paper's draft-model training used **Open-PerfectBlend** — a mix of 38.9% code,
39.4% math, 17.6% chat, and 4.1% instruction-following data. A sensible Aviskaar-specific starting
mix shifts that weighting toward code (roughly 70-80% source code, with the remainder split across
code-adjacent natural language, general text, and light instruction-style data), since code
generation and completion is the explicit target task, not general chat.

### Filtering, deduplication, and licensing

Three things need to happen before any of this data is trained on, all standard practice for code
LLMs and mostly inherited for free from using The Stack v2 rather than raw GitHub scrapes:

- **License filtering** — train only on permissively licensed code (MIT, Apache-2.0, BSD, and
  similar); The Stack v2 does this filtering upstream.
- **Near-duplicate removal** — source repositories are heavily duplicated (forks, vendored
  dependencies, copy-pasted boilerplate); training on near-duplicates wastes compute and can hurt
  generalization. The Stack v2's dedup pass handles the bulk of this.
- **Respecting opt-outs** — BigCode provides an "Am I in The Stack" tool so code authors can request
  removal; any derived training set should honor exclusions applied upstream.

**Contamination guard**: benchmark sets used for evaluation later (HumanEval, MBPP, LiveCodeBench —
the same ones referenced in the DSpark paper's evaluation protocol) must be explicitly excluded from
the training corpus, or any later capability claims are meaningless.

### A tokenizer of its own

The training script currently borrows the GPT-2 tokenizer (via `tiktoken`) purely as a placeholder —
it's a natural-language tokenizer, not tuned for code syntax (indentation, symbols, camelCase/
snake_case splitting all tokenize inefficiently). A real training run should first train a
32,000-vocabulary byte-pair-encoding tokenizer directly on a sample of the code corpus, matching the
`vocab_size: 32_000` already defined in `KIMI_K27_MINI_CONFIGS` — code-aware tokenizers routinely cut
token counts per file by 10-20% versus a natural-language tokenizer, which directly reduces both
training cost and served context pressure.

### Practical acquisition path

The Stack v2 is large enough (multi-terabyte) that downloading it wholesale isn't necessary or
advisable — Hugging Face `datasets` supports streaming directly from the hub, so training can pull
shards on demand without provisioning matching local/cloud storage up front. This also composes
cleanly with the rented-GPU training plan: spin up the instance, stream the corpus, train, checkpoint
— no separate multi-terabyte data-staging step.

### Optional stretch: synthetic augmentation

Several recent small-model efforts (Microsoft's Phi family being the most visible example) have
shown that a slice of high-quality *synthetic* code and explanation data — generated by a larger
existing code model and filtered for correctness — can meaningfully improve a small model's sample
efficiency. This isn't required for Aviskaar's first real training run, but it's a natural follow-on
experiment once a baseline trained purely on The Stack v2 exists to compare against.

---

# Closing

Aviskaar is small on purpose. Every parameter that was cut was cut so the *ideas* — compressed
latent attention, extensible rotary position encoding, load-balanced sparse expert routing — stay
inspectable, trainable, and affordable, instead of locked behind a cluster only a handful of labs can
run. The bet is that understanding a frontier architecture by actually training one, at whatever
scale that takes, teaches more than reading about it ever could.
