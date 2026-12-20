# A local Rust coding agent from scratch

**Decision record, 2026-12-17.** Build a 126M decoder in `tnsr` for one
16 GB RTX 4080. Target 8,192 tokens of native context. Start experiments at
1,024. The full network has passed short synthetic CUDA updates through
8,192 tokens using streaming attention and fused SwiGLU. The [first local
pilot](rust-agent-pilot.md) improved held-out loss on Rust and roughly
matched a unigram baseline. Sustained training and agent quality are still
untested. The [scaling study](rust-agent-scaling.md) compares five
model sizes on the same GPU. No production run is scheduled.

See the [versioned interfaces](../integrations/rust_agent/README.md) for the
shared split, tokenizer, training records, checkpoints and evaluation protocol.

See the [long-context experiment](rust-agent-context.md) for activation
checkpointing, hybrid attention, grouped queries and cached decoding.

The [diagram research plan](rust-agent-diagrams.md) extends the Rust agent
with architecture edits, SVG flame graphs and a later experiment on reading
screenshots. The [persistent tool library proposal](rust-agent-tool-library.md)
tests whether the agent can save time by finding, reusing and revising
Rust programs it wrote in earlier requests.

The [Bash curriculum and RL plan](rust-agent-bash-rl.md) starts with
read-only commands on synthetic filesystems. The [preparation guide](../integrations/rust_agent/bash/README.md)
covers local reading material, command demonstrations and held-out tasks.

## What success means

Given a failing Rust test or a concrete change request, retrieve relevant
code, propose a small patch, read compiler or test feedback, and revise it.
The first useful milestone is a local editor that fixes held-out tasks in
Apollo Router and unfamiliar crates. Track how many patches compile and
pass hidden tests on the first attempt and after two repairs. Compare
against the existing [byte infill baseline](../examples/coding_agent/infill/README.md)
on tasks it can express. Keep its weights and data separate.

The main hypothesis is that Rust specialization, retrieval and executable
feedback can make a small model useful on focused edits. Multi-file planning
and reliable autonomous debugging are open questions. Measure those separately
before expanding tool permissions or scaling the model.

## Decoder

| Component | Choice |
|---|---|
| Transformer | 16 pre-norm causal blocks, width 768, no biases |
| Attention | 12 full heads, 64 features each, packed QKV and output projection |
| Positions | Split-half RoPE on Q and K, base 10,000, positions starting at zero |
| Normalization | Two learned RMSNorm scales per block and one final scale, epsilon 1e-5 |
| Feed-forward | SwiGLU, two 768 to 2,048 projections and one 2,048 to 768 projection |
| Vocabulary | 16,384 including control tokens, shared input and output matrix |
| Numerics | BF16 matrix operands and outputs, FP32 residuals, norms, rotary math, softmax, loss, master parameters and optimizer state |
| Initialization | Seeded Xavier uniform matrices and unit scales for the first experiments |

The count is `16,384 × 768 + 16 × (4 × 768² + 3 × 768 × 2,048 + 2 × 768) + 768 = 125,854,464`.
Tying saves 12,582,912 weights. Rotary positions allow a different sequence
length per compiled graph with the same weights. Useful context must still
be learned and tested at each length.

The [decoder](../crates/tnsr-nn/src/nn/rotary_decoder.rs) exposes
`RotaryDecoderConfig::RUST_126M`, `RotaryDecoder::new`, named parameters,
`forward` and `loss`. Use exact integer IDs shaped `[batch, sequence]`.
For weights-only restores, deserialize the archive config from
`NamedParameters::load` and pass it with the loaded tensors to
`RotaryDecoder::from_parameters`. This checks names and shapes without a
second model allocation.

The caller shifts labels by one. The current mean loss includes every
position. Use full sequences until masked training is implemented. The
[normalization and rotary primitives](../crates/tnsr-nn/src/nn/rotary.rs) also work in
FP32 reference graphs. The existing GPT has learned positions, LayerNorm
and a different feed-forward block. Its checkpoints and KV cache layout
are specific to that architecture.

## What fits today

Run the bounded [capacity probe](../examples/rotary_decoder_probe.rs) from
the repository root on a CUDA machine.

```sh
cargo build --release --features cuda --example rotary_decoder_probe
target/release/examples/rotary_decoder_probe 1024
target/release/examples/rotary_decoder_probe 2048 --streaming
target/release/examples/rotary_decoder_probe 8192 --streaming-swiglu
```

Dense probes accept 128, 256, 512, 1024 or 1536 tokens. Streaming also
accepts 2048, 3072 and 4096. Use `--streaming-swiglu` for 8192 to limit
saved feed-forward activations. Each invocation initializes
fresh weights with seed 42 and runs two batch-one updates on the same
synthetic next-token sequence. It uses mixed BF16, compact softmax gradients,
incremental allocation reuse, direct master bindings and resident AdamW
at 1e-4 with global norm clipping at 1. It reads no corpus and writes no
checkpoints. CUDA compilation and the first update are outside the second
update timing.

### Dense baseline

| Tokens | CUDA pool peak used / reserved (MiB) | Loss before updates 1 → 2 | Update 2 (ms) | Tokens/s on update 2 |
|---:|---:|---:|---:|---:|
| 128 | 3,998 / 4,032 | 9.73198 → 9.22857 | 42.7 | 3,000 |
| 512 | 5,142 / 5,152 | 9.75216 → 9.49223 | 63.8 | 8,028 |
| 1,024 | 7,479 / 7,520 | 9.74550 → 9.55433 | 133.7 | 7,661 |
| 1,536 | 10,825 / 10,880 | 9.74059 → 9.59309 | 204.0 | 7,531 |

### Streaming attention on the same RTX 4080

| Tokens | Fused SwiGLU | CUDA pool peak used / reserved (MiB) | Loss before updates 1 → 2 | Tokens/s on update 2 |
|---:|:---:|---:|---:|---:|
| 512 | off | 4,754 / 4,800 | 9.75228 → 9.49233 | 8,776 |
| 1,024 | off | 5,736 / 5,792 | 9.74551 → 9.55429 | 11,893 |
| 1,536 | off | 6,767 / 6,816 | 9.74063 → 9.59280 | 13,066 |
| 2,048 | off | 7,797 / 7,840 | 9.73695 → 9.61329 | 13,818 |
| 4,096 | off | 11,920 / 11,968 | 9.74407 → 9.66497 | 12,482 |
| 4,096 | on | 7,300 / 7,360 | 9.74407 → 9.66497 | 13,529 |
| 8,192 | on | 10,925 / 11,008 | 9.74556 → 9.69475 | 9,579 |

All 16 layers used streaming forward and backward. The 1,536-token
peak fell by 4,058 MiB versus dense. At 4,096, enabling the existing
SwiGLU fusion saved a further 4,620 MiB. Check the reported pair counts
when comparing runs. The online computation changes BF16 rounding
boundaries and can change the training trajectory.

A second 8K probe after caching the shared mask check reached 9,679 tokens/s
on update two, with identical displayed losses and peak memory. Setup
including compilation took 9.02 seconds on that run. With the compact
position mask, the 8K probe reached 9,496 tokens/s on update two, with
the same displayed losses and peak pool usage. Each mask now needs two
position vectors and one scalar on the host (64 KiB plus four bytes at 8K).
[CUDA tests](../crates/tnsr-cuda/src/ptx/mixed/attention_training_online/streaming/tests.rs)
compare O, dQ, dK and dV with an independent FP64 reference at 192 tokens
and analytic prefix means and gradient sums at 8,192. The latter uses
two heads with uniform causal probabilities. The tests also check that
shared mask and score nodes are skipped and unsupported shapes are rejected.

These are short samples on the RTX 4080. Pool counters exclude the desktop,
driver and allocations outside that pool. The loss change checks that the
updated model can fit a repeated input. It says nothing about Rust quality.
The subsequent [three-minute Rust runs](rust-agent-scaling-results.md)
averaged 10,876 supervised targets/s at 126M and 7,424 at 250M with
1K context. These rates exclude setup, validation and checkpoint writes.
Measure longer samples at each context length before budgeting a full run.

### Why the context ceiling matters

Four FP32 copies for parameters, gradients and two moments require about
1.88 GiB. Resident updates also stage new state. At batch one, just one
saved attention tensor per layer costs `16 × 12 × sequence² × bytes`.

| Sequence | BF16 across layers | FP32 across layers |
|---:|---:|---:|
| 1,024 | 0.375 GiB | 0.75 GiB |
| 2,048 | 1.5 GiB | 3 GiB |
| 4,096 | 6 GiB | 12 GiB |
| 8,192 | 24 GiB | 48 GiB |
| 16,384 | 96 GiB | 192 GiB |

The dense baseline keeps both FP32 probabilities for backward and
BF16 operands, plus temporary tensors. The dense path materializes one shared
causal mask on the device. Extrapolating the last three pool measurements
with a quadratic gives about 15,180 MiB at 2,048. Only 15,311 MiB was free
before probing, so the dense 2K case remains untested. At 8K the FP32 logits alone
take 512 MiB. Inference is a separate problem. A BF16 K/V cache at 8K
would occupy 384 MiB per sequence for this model.

## Framework work in dependency order

1. **Implemented and tested.** RMSNorm, RoPE with position offsets, bias-free
   packed attention, SwiGLU, tied embeddings, dense causal forward and indexed
   loss. CPU tests check exact shape/count contracts, prefix independence and
   finite differences on each parameter tensor including a repeated token.
   A tiny mixed-BF16 CUDA test checks loss and all parameter gradients
   against the CPU reference within floating-point tolerances.
   The opt-in `ResidentAdam::new_adamw_with_graph_replay` applies decay
   directly to weights. The existing Adam constructors retain coupled L2.
   CUDA tests cover standalone and batched updates, clipping and moment
   equations. AdamW rejects experimental borrowed BF16 gradients and BF16
   master shadows because those paths generate their own Adam kernels.
2. **Implemented for the 126M decoder.** The
   [early streaming planner](../crates/tnsr-cuda/src/ptx/mixed/attention_training_online/streaming.rs)
   extends [issue #30](https://github.com/tninesling/tnsr/issues/30).
   It recognizes a complete pair before allocating the ordinary graph and
   reuses the existing generated online forward, dQ and dK/dV kernels.
   These save three FP32 statistics per row and head (18 MiB across 16
   layers at 8K), then recompute the causal tiles during backward.
   The original [V25 comparison](transformer-training-parity.md#v25-complete-online-attention-with-asynchronous-staging)
   uses a late replacement and retains the dense buffers. It remains
   available for historical comparisons.
3. **Limits and follow-up.** Set `MixedOptions::streaming_attention_layers`
   to the expected number of pairs with compact softmax gradients and
   resident mixed execution. The default is zero. A count mismatch or
   unsupported layout fails construction. The current path handles D64,
   full 64-token tiles through 8,192, self-attention and no dropout.
   The planner recognizes literal masks and exact position comparisons.
   It skips the GPU mask when all uses are closed. Add tail and offset
   support and validate more layouts
   before generalizing. See [FlashAttention](https://arxiv.org/abs/2205.14135)
   for the algorithm. Measure sustained step time and device headroom
   with accumulation and real batches. Reserve block checkpointing and
   chunked vocabulary projection for additional memory pressure.
4. **Before a long run.** The [bounded trainer](../examples/rust_agent/)
   supports the shared tokenizer and packed records, target-weighted
   accumulation, token scheduling, validation and atomic restart. The
   [qualification check](../integrations/rust_agent/qualify.py) compares
   uninterrupted and resumed synthetic updates. The
   [first real-data checks](rust-agent-pilot.md) found 29% padding
   and a gap to a bigram baseline. Expand the pilot corpus and establish
   sustained throughput before scheduling longer stages.
5. **Serving.** Implement incremental RoPE decoding and a device KV cache.
   Test prefill plus token-by-token decoding against full forward at multiple
   offsets. Use retrieval to keep the current file, related definitions,
   diagnostics and generated edit inside the tested context window.

## Data and leakage controls

Train a byte-level BPE on the training split, preserve whitespace and arbitrary
bytes, and reserve IDs for BOS/EOS, repository and file boundaries, FIM
prefix/suffix/middle, user, assistant, tool call and result. Check round trips
on Rust macros, Unicode and long indentation. Measure tokens per source byte
and the fraction of Router edits that fit each context length.

Treat 5–8B unique tokens and 10B token exposures as planning estimates.
Measure after deduplication and tokenization. Publish counts by source,
repeat factors and exclusions locally. Keep the sampling weights adjustable.

| Share of pretraining tokens | Candidate source |
|---:|---|
| 45% | Rust crates, tests and examples from a broad repository corpus, including Router and its dependencies |
| 10% | Other languages for transferable code patterns, e.g. filtered [The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2) |
| 15% | General and educational English, e.g. [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) |
| 10% | Rust books, crate documentation, API examples, systems texts |
| 10% | CS papers, e.g. the [Common Pile arXiv collection](https://huggingface.co/datasets/common-pile/arxiv_papers), filtered for relevance and extraction quality |
| 5% | Math, logic and worked algorithm problems |
| 5% | Teacher-generated programming examples with executable checks |

At local [Apollo Router](https://github.com/apollographql/router) revision
`4033990bb`, 1,021 tracked Rust files total about 22.8 MB. The earlier
lockfile survey found 794 reachable registry packages across dependency
edges, 172 exact versions cached locally. This inventory spans optional,
development and platform dependencies. Resolve the actual feature and
target graph, record versions and checksums, and avoid building dependencies
during collection. Router is valuable for specialization and evaluation.
Its size calls for a broader Rust corpus to limit repetition.

Split repository families and commit history **before** fitting the tokenizer,
generating examples or building retrieval indexes. Reserve later Router
changes for a temporal test and unrelated crate families for generalization.
Use the parent tree of each held-out change. Exclude the solution, future
docs, forks, near duplicates and hidden tests from prompts and training.
Scan for secrets and generated or vendored duplicates. Track provenance,
licenses and permitted uses per source. Check Router and each dependency
individually. Keep private source local unless external sharing is approved.

## Training recipe to test

Mix language and code from the beginning. Start with causal next-token loss,
then compare converting 30% of code examples to fill-in-the-middle against
a causal-only control. Use file paths and related definitions, implementation
and tests in dependency-aware order when available. Use unrelated examples
as separate documents and test boundary masking. Evaluate whether longer
contexts help when the needed definition is genuinely far from the edit.

| Stage | Sequence | Planned exposures | Purpose |
|---|---:|---:|---|
| Foundation | 1,024 | 3B | Language, syntax, single functions |
| Code | 2,048 | 3B | Infill, traits, tests, short modules |
| Repository | 4,096 | 2B | Related files and dependency APIs |
| Native target | 8,192 | 1.5B | Multi-file edits and diagnostics |
| Optional extension | 16,384 | 0.5B | Long-range ablation after 8K passes |

If extension fails, spend the last 0.5B at 8K or stop on validation
saturation. Keep some shorter examples in later stages. Test RoPE scaling
against the original base before extending beyond 8K. Consider 32K only
if 16K demonstrates useful gains. A larger GPU can support an equal-compute
comparison of a smaller long-context model and a larger short-context model.

Start the pilot with AdamW, betas 0.9 and 0.95, epsilon 1e-8, decay 0.1
on matrices, zero on norms, global norm clip 1.0. Try a peak rate of 3e-4,
1% token warmup and cosine decay to 10% of peak. Target 65,536 valid
tokens per update by gradient accumulation. At batch one and 1K that means
64 microbatches. Scale each mean loss by its fraction of valid tokens
before accumulation and clip once per update. Tune on the pilot.

### Supervision and evaluation

After pretraining, test supervised fine-tuning with candidate pools of 50k
Rust instructions, 50k compiler repairs, 25k algorithms, 25k test-writing
tasks, 10k repository edits and 5k tool trajectories. Deduplicate and retain
only verifiable examples. Use a larger teacher to propose tasks, concise
worked explanations, tests and patches. Replay them in isolated workspaces
with restricted network, time and resources. Verify tests catch the bug
before accepting a fix. Mask prompts and tool results from the target loss.
Compare direct edits with worked solutions and compiler-guided revisions
on the same tasks. Consider execution-based reinforcement learning only
after a measurable supervised baseline.

Freeze prompts, retrieved files, decoding settings, budgets and hidden
tests. Report denominators and results by task, repository and context.

- **Pretraining.** Record validation loss by source, bits per byte across
  tokenizers, infill exact match, compilation and functional tests.
- **Code.** Report patch application, Cargo check and hidden-test pass@1.
  Count timeouts and invalid outputs as failures. Reject disabled tests,
  unrelated rewrites and changes outside the allowed files.
- **Agent.** Compare a single attempt, retrieval, and retrieval plus up to
  two feedback-driven repairs. Track task success, regressions, tool calls,
  generated tokens, wall time and peak memory. Keep hidden-test feedback
  outside the repair loop.
- **Context.** Move the same required definition progressively farther from
  the edit. Compare full input with truncation and retrieval at matched
  generation budgets. Promote longer contexts only when distant-dependency
  tasks improve without material short-task regression.
