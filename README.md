# Tnsr

A tensor library, written in Rust.

The root `tnsr` package re-exports the public API. The
[workspace map](docs/workspace.md) covers the eleven implementation crates,
their dependency graph and package-specific checks.
See [scaled FP8](docs/fp8.md) for calibration, fake quantization, and native CUDA projections.
The [FP8 training guide](docs/fp8-training.md) covers mixed-precision training and verification.

# Overview

Tensors are core to modern ML. To train a model, you describe a computation which operates on tensors. In `tnsr`, you build a tensor from constants, inputs, and trainable parameters. These can be added, subtracted, etc to build up a tensor expression. Tensor expressions can be evaluated directly, but they are often compiled into kernels that take advantage of specialized hardware.

The `tnsr` runtime can execute a tensor expression in a few different ways:
1. It can execute the expression directly using naive implementations of each operation on CPU.
2. It can JIT-compile the expression to PTX kernels, which are then executed on GPU.


## Computation as a graph

The first step to compiling the expression is lowering it into a computation graph. Each node in the graph represents an operation (e.g. addition, multiplication) or a tensor (e.g. input, constant). The edges represent the flow of data between nodes. A graph can be optimized by combining or reordering nodes to improve performance.

## Autograd

A good autograd engine is the heart of any good tensor framework.

One way to do automatic differentiation is to implement explicit forward and backward calculations for each operation. In the forward pass, we calculate the output of each node given its inputs. In the backward pass, we calculate the gradients of each input given the gradient of the output. This applies the chain rule of calculus to propagate gradients back through the graph.

In `tnsr`, the gradient computations are appended to the computation graph as additional nodes. This reduces the API surface of the executor implementations, which means the gradient definitions do not need to repeated for each hardware platform.

## Graph rewrites

Graph rewrites replace supported subgraphs while respecting the selected
numerical policy. Expression optimization defaults to structural round trips
such as double transpose and double negation. Arithmetic reassociation and
exp/log cancellation require explicit
`graph::rewrite::RewriteNumerics::RealAlgebra` through
`optimize_expr_with_numerics`; those identities can change rounding, signed zero,
NaNs and infinities. Unsupported expression encodings retain their structure.

PTX reductions default to `ptx::PtxReductionMode::Strict`, which preserves
increasing-index accumulation. Explicit `DeterministicTree` and `Online` modes
permit fixed cooperative trees, including small F32 convolution weight gradients
with long reduction axes. Those trees are repeatable for a fixed schedule but
can round differently from strict mode. Half-storage convolution weight
gradients retain serial accumulation.

Forward and input-gradient convolutions with kernel area at most 121 use
structured channel/row/column loops and hoisted plane offsets. This avoids
repeated flat-index division while retaining product order and storage
conversions; larger kernels retain the generic lowering.

## Operator fusion

After rewriting the graph, we can apply operator fusion. This combines multiple operations into a single kernel. For example, the sequence of operations `A + B + C` can be fused into a single kernel that computes the sum of three tensors in one pass. This helps reduce memory bandwidth because the fused computation keeps the intermediate results in registers instead of writing them back to memory.

## Memory reuse

CPU and tiled PTX executors perform liveness analysis on every execution and
return dead intermediate buffers to exact-size pools. Outputs and gradients
remain available until the next execution; gradients can be returned earlier
with `release_gradients`. Consequently, `get_value` is only guaranteed for
pinned output and gradient nodes after execution.

## Decoder-only GPT

`tnsr::nn::Gpt` composes learned token and position embeddings, causal
transformer blocks, final layer normalization, and a tied language-model head.
Indexed embedding and cross-entropy operations avoid one-hot vocabulary tensors
and support autograd on both CPU and tiled PTX executors.

Run the self-contained character-level training and generation example on CPU:

```bash
cargo run --release --example gpt
```

Enable CUDA to use an available NVIDIA GPU automatically:

```bash
cargo run --release --features cuda --example gpt
```

The example uses cached greedy decoding. For incremental inference, create a
session with a fixed batch size and append a prompt or one or more new tokens:

```rust,ignore
let mut decoder = gpt.decoder(tnsr::Backend::Cpu, 1)?;
let prompt_logits = decoder.decode(&[12, 34, 56])?;
let next_logits = decoder.decode(&[78])?;
decoder.reset()?; // Reuse the session for another prompt.
```

`decode` accepts row-major `[batch, new_tokens]` IDs and returns logits for the
new positions. With CUDA enabled, `Backend::Ptx` keeps projected keys, values and
weights on the GPU. Generated CUDA attention scans only the live prefix without
materializing scores, probabilities or concatenated K/V. `decoder_with_capacity`
limits context storage. Reset after
changing model weights; appending beyond capacity returns an error.
`generate_cached` preserves `generate`'s sliding-window behavior by rebuilding
the retained context when learned positions restart. See
[KV cache measurements and API](docs/kv-cache.md).

### Local inference and serving

Use `tnsr-hf` for local model inspection, generation and export. The
[Chat Completions server](crates/tnsr-serve/README.md) supports streaming
and Qwen tool calls on loopback. Both commands default to CPU. For a
local Qwen2.5-Coder-7B-Instruct Q4_K_M GGUF on CUDA, run

```sh
cargo build --release --locked --features cuda -p tnsr-hf -p tnsr-serve
target/release/tnsr-hf cuda-plan /path/to/qwen.gguf
target/release/tnsr-hf generate /path/to/qwen.gguf 'What is 2+2?' --cuda
target/release/tnsr-serve --model /path/to/qwen.gguf --id coder --cuda
```

For native Rust LM and GRPO checkpoints, [post-training quantization](docs/native-quantization.md)
exports a standalone CPU model with Q8_0, Q4_0 or mixed weights.
[Quantization-aware training](docs/quantization-aware-training.md) can
fine-tune those models on CPU and check exported logits against the training graph.

See the [model qualification results](docs/local-model-qualification.md)
for supported inputs and GPU memory requirements. The
[Safetensors migration guide](docs/safetensors-migration.md) covers
legacy checkpoint compatibility and restart verification.

### Training a coding agent

See the [126M Rust agent design](docs/rust-coding-agent.md) for the rotary
decoder, RTX 4080 measurements, training recipe and evaluation plan.

For longer GPU runs, [Rust span pretraining](examples/coding_agent/infill/README.md)
trains a 25.5M-parameter GPT to reconstruct missing code. It uses GPU-resident
Adam, validation on separate files and resumable checkpoints.

The [coding agent example](examples/coding_agent/README.md) trains a small
GPT to replace a marked span of Rust, inspect the revised code and stop.
It includes JSONL datasets, checkpoint loading, cached decoding and an
exact-match evaluation. Run from the repository root with a fresh output path.

```bash
cargo run --release --features cuda --example coding_agent -- train --output target/my-agent
cargo run --release --features cuda --example coding_agent -- eval target/my-agent --data examples/coding_agent/test.jsonl
```

Omit `--features cuda` for CPU. The example uses `Gpt::named_parameters`
for portable checkpoints and `Gpt::forward_with_logits_from` to skip the
output projection on prompt positions that never contribute to the loss.

## Tile representation

For GPU hardware targets, we take advantage of tiling to improve memory access patterns. Tiling breaks down large tensor operations into smaller blocks (tiles) that fit into the faster shared memory of the GPU. This allows threads within a block to cooperate and share data, reducing the number of global memory accesses. It also allows coalesced memory accesses, which improves bandwidth utilization. The smallest primitive is a register tile, which corresponds to the size of a warp. The 16x16 register tile comes directly from the [ThunderKittens] project, which provides high-performance C++ templates for CUDA kernels.

The PTX backend selects a `MatMulSchedule` from target capabilities and uses
it for both lowering and launch configuration. Nonzero-K batched matmuls can
fuse bias, activation, and residual epilogues into one launch, including batch
broadcasts. TF32 is available on SM80+; select full F32 operands explicitly with:

```rust
use tnsr::ptx::PtxExecutor;
use tnsr::tile::MatMulPrecision;

let mut executor = PtxExecutor::try_new()?;
executor.set_matmul_precision(MatMulPrecision::StrictF32);
```

`MatMulPrecision::Tf32x3` uses three corrected TF32 products with f32 storage and
accumulation. See [45 training measurements](docs/training-tf32x3-performance.md)
for the opt-in policy, numerical checks, and complete-update benchmarks.

See [fusion measurements](docs/fusion-baseline.md#stage-6c-target-aware-schedules-and-batched-epilogues)
for schedule limits, numerical parity, and transformer/GPT benchmarks.

# Comparison to candle

HuggingFace's [candle] is a library focused on inference. It uses C++ implementations of CUDA kernels for GPU execution. In `candle`, each tensor operation is fallible and thus returns a `Result`. This means that instead of writing `a + b + c`, you need to propagate errors with `((a + b)? + c)?`.

The `Tensor` operations in `tnsr` are infallible because they simply build an expression tree.

# Comparison to burn

Burn aims to encode more information about tensors in the type system. A `burn::Tensor` is parameterized by its backend and its rank. In `tnsr`, the tensor operations are hardware-agnostic, since they just describe a computation. The backend execution is handled separately by the runtime, which discovers available hardware features and can schedule across heterogeneous devices.

# Development

## CUDA Support

Enable the tiled PTX backend with `--features cuda`. `Runtime::new()` selects
it automatically and falls back to CPU if GPU initialization fails. Explicit
`Backend::Cuda` and `Backend::Ptx` selections both use the tiled executor and
return initialization errors instead of falling back. `runtime.backend()` reports
`Backend::Ptx` for either GPU selection. The `ptx` feature remains a compatibility
alias and is no longer required to select tiled execution.

The static executor and checked-in kernels have been removed. Direct users of
`tnsr::cuda::CudaExecutor` should use `tnsr::ptx::PtxExecutor` or `Runtime`.

## Benchmarking

Benchmarks are defined in `benches/` using `criterion`. To run the benchmarks:

- `cargo bench --bench cpu` - Benchmark SIMD kernels against naive
  implementation on CPU.
- `cargo bench --bench gpu --features cuda` - Benchmark tiled PTX execution on GPU.

See [complete decoder-training measurements](docs/transformer-training-performance.md)
for BF16 forward/backward, clipping and Adam throughput, PyTorch eager/compiled
controls, numerical qualification, and GPU memory/capacity results.
Use these larger workloads to guide training optimizations; keep LeNet as a
correctness smoke test.
Track the ongoing [PyTorch parity work](docs/transformer-training-parity.md) for
qualified complete-update improvements and the remaining gaps.

## Tracing

Trace spans are collected using the `tracing` crate. To get a JSON dump of
Chrome-compatible trace events, use `tnsr::init_chrome_tracing` at the
start of your program. The resulting trace file can be loaded in Perfetto.

[candle]: https://github.com/huggingface/candle
[ThunderKittens]: https://github.com/HazyResearch/ThunderKittens

### Half precision

`Runtime::<half::f16>` and `Runtime::<half::bf16>` support CPU and tiled PTX
execution. CPU matmul and reductions accumulate in f32.

The PTX backend keeps graph buffers in native 16-bit storage, including fused
pointwise, reduction, and batched matmul regions, with f32 scalar computation and
accumulation. Eligible matmuls use native FP16 tensor cores on SM70+ or BF16 tensor
cores on SM80+, including fused epilogues. Small shapes and
`MatMulPrecision::StrictF32` use increasing-K scalar f32 accumulation.
`AllowTf32` permits these native half tensor-core schedules as well as TF32 for
f32 graphs; it never converts an f32 graph to FP16/BF16.

Native BF16 PTX requires SM80+. On older GPUs, automatic runtime selection falls
back to CPU; explicitly selecting a GPU backend returns an initialization error.
Half embedding gradients sum repeated indices in f32 per output element and narrow once, avoiding atomics
on half buffers; this correctness fallback can be slower for large vocabularies.

### Automatically fused online attention

The PTX compiler has an experimental `PtxReductionMode::Online` policy that
composes an exponential-normalizer rewrite with compatible weighted-sum
consumers, then generates ordinary scalar loops with carried state. Eligible f32 inference avoids materializing score and
probability matrices, including attention inside the existing transformer API.
The same normalization rule also works without attention or matmuls.
See [online attention](docs/online-attention.md) for activation, legality checks,
benchmarks and current schedule limits.

## Explicit derivative and attention precision options

`TensorGraph::with_gradients_with_options` accepts
`graph::GradientOptions { compact_softmax: true }` for an opt-in derivative on
locally f32 softmax regions, including inside mixed graphs. It changes
floating-point operation order; default `with_gradients` retains primitive
differentiation. BF16 softmax, interior casts, unsupported shapes and escaping
normalization intermediates retain the primitive path. Casts surrounding an
eligible region preserve their storage-rounding boundaries.
Probabilities still materialize, so this does not provide memory-linear
attention backward.

`nn::GptDecoderOptions` can select `nn::GptAttentionPrecision::Bf16` and
`nn::GptPrefillMode::Auto`. This changes attention/cache precision while model
weights, projections, feed-forward computation and returned logits remain f32.
See [KV cache options](docs/kv-cache.md) and the Rust API documentation.
