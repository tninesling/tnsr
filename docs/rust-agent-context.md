# Longer context on one 16 GB GPU

Start with the 45M decoder, the same tokenizer and one sequence per microbatch.
Measure the cost of recomputing activations independently of any changes to
what the model can attend to. Retain the dense checkpoint as the control.

## Ownership

* [tnsr-core](../crates/tnsr-core/src/lib.rs) implements graph differentiation
  and activation lifetimes. [tnsr-tile](../crates/tnsr-tile/src/lib.rs)
  lowers tensor graphs to Tile IR. [tnsr-cuda](../crates/tnsr-cuda/src/lib.rs)
  generates PTX and executes the training plan.
* [tnsr-nn](../crates/tnsr-nn/src/nn.rs) provides the rotary decoder, packed
  grouped projections and caller-supplied masks. Its existing
  `tnsr::nn::RotaryDecoder` path remains available.
* [tnsr-lm](../crates/tnsr-lm/src/lib.rs) owns experiment presets, model configuration,
  logical layer policies, the language modeling loss and FFN checkpoint selection.
* [tnsr-inference](../crates/tnsr-inference/README.md) handles FP32 CPU decoding
  and per-request KV storage. Each pass through shared weights gets an independent
  cache. Absolute positions drive RoPE even when a local ring wraps.
* `rust_agent` ties these together for data loading, optimization, checkpoint
  files, generation and scoring. The example uses `tnsr-lm` and
  `tnsr-inference` through development dependencies. See the
  [workspace map](workspace.md) for the full dependency graph.

## Execution choices

All switches below apply to both `rust_agent train` and `rotary_decoder_probe`.
Omitting them preserves the full causal multi-head baseline.

| Switch | Behavior | Weight compatibility |
| --- | --- | --- |
| `--checkpoint-ffn` | Recompute the intermediate gate and up projections and SwiGLU activations when backward needs them. Keep the residual boundaries. | Same weights and attention semantics |
| `--window 512` | Attend to the current token and at most 511 predecessors at each layer. | Same weights, different attention |
| `--window 512 --global-every 4` | Use full causal attention at logical layers 4, 8 and 12 on the 45M preset. Other layers use the window. | Same weights, different attention |
| `--kv-heads 2` | Share each K/V head across four contiguous query heads on this preset. | Requires matching grouped weights or fresh initialization |

For general graphs, apply `checkpoint_activations` to selected forward nodes
after differentiation. `checkpoint_every` offers a simpler interval policy
for chains. The decoder selects FFN regions using the parameter identities so
attention stays outside the recompute region. Recomputing can reduce peak live
memory at the cost of extra work. The actual tradeoff depends on scheduling,
fusion, the allocator and sequence length.

The streaming planner validates the symbolic mask before eliminating score
and mask storage. It skips disjoint 64 × 64 tiles in forward, dQ and dK/dV
and masks boundary tiles element by element. The supported path uses 64-wide
heads, compact softmax gradients and multiples of 64 tokens through 8,192.
A window at least as large as the input has full causal semantics. At 8,192
tokens a 512-token layer visits 1,116 tile pairs per head versus 8,256 for
full causal attention. Nine such layers and three global ones cut tile visits
by about 65%. End-to-end throughput still includes projections, FFNs and loss.

With grouped queries, the training graph broadcasts compact K/V projections
across query groups before attention. Training may materialize expanded
tensors. Cached CPU decoding keeps K/V compact. At 8,192 tokens the theoretical
FP32 KV payload per stream is 384 MiB dense, 114 MiB hybrid, or 28.5 MiB hybrid
with two KV heads. These figures exclude weights, temporaries and allocator
slack and do not predict training VRAM. Grouping also changes the 45M preset
from 44,577,280 to 39,858,688 trainable parameters.

## Verification before a GPU run

```sh
cargo test --workspace --lib
cargo test --example rust_agent
cargo test --features cuda --example rotary_decoder_probe
cargo test -p tnsr-cuda --features cuda --lib attention_training_online::streaming::tests::window::
cargo run --features cuda --example rotary_decoder_probe -- 8192 \
  --model 45m --streaming-swiglu --plan-only \
  --window 512 --global-every 4 --checkpoint-ffn
```

The plan-only probe builds and differentiates the synthetic graph on the host
without acquiring a CUDA context. Expect 12 streaming pairs, 9 local pairs and
12 SwiGLU pairs. It checks eligibility. Kernel execution, numerical accuracy
on device and memory consumption require a GPU run.

## Initial host results

The 8,192-token 45M probe recognized all 12 streaming attention pairs and
12 SwiGLU pairs for dense, FFN checkpointing alone, hybrid alone and both.
The hybrid runs had nine local layers. Grouping into two KV heads also
passed the pattern check with both features enabled.

The small CPU test `checkpoint_gradients_match_for_grouped_looped_hybrid`
uses three physical layers, five logical layers, two KV heads, a three-token
window and a six-token input. It compared every parameter gradient and the
loss before and after checkpointing. Both matched exactly at each precision.

| CPU graph | Peak live tensor bytes | With FFN checkpointing | Reduction |
| --- | ---: | ---: | ---: |
| FP32 | 163,440 | 118,956 | 27.2% |
| BF16 | 163,440 | 122,732 | 24.9% |

These are `SimpleExecutor` liveness statistics for a tiny graph. Its storage
and fusion behavior differ from the CUDA training executor. The measurements
do not establish either a VRAM saving or a throughput change on a GPU.

A follow-up on the 45M CUDA probe found small gradient differences with
FFN checkpointing at 1,024 and 2,048 positions, including with paired
SwiGLU fusion disabled. At 2,048 positions the first reported gradient norms
were 1.2980 without replay and 1.2986 with replay. Checkpointing remains
opt-in. Leave it disabled for controlled comparisons until the source of the
difference is understood.

## Pilot preparation

The [long-context preparation tools](../integrations/rust_agent/long_context/README.md)
rebuild contiguous Rust packs, audit overlap, generate a matched distance
panel and prepare a two-arm plan. The [benchmark runner](../integrations/rust_agent/long_context/bench/README.md)
automates the device comparison below. It defaults to a dry run.

## First device comparison

When the card is free, verify CUDA availability and run
`cargo test -p tnsr-cuda --features cuda --lib streaming_window_forward_and_gradients_match_independent_oracle`.
The oracle test skips on machines without a device. Then build the probe once.

```sh
cargo build --release --features cuda --example rotary_decoder_probe
probe=target/release/examples/rotary_decoder_probe
for s in 1024 2048 4096 8192; do
  for variant in dense replay hybrid both; do
    case "$variant" in
      dense)  set -- ;;
      replay) set -- --checkpoint-ffn ;;
      hybrid) set -- --window 512 --global-every 4 ;;
      both)   set -- --window 512 --global-every 4 --checkpoint-ffn ;;
    esac
    echo "$s $variant"
    "$probe" "$s" --model 45m --streaming-swiglu --steps 12 "$@" || break 2
  done
done
```

Use a fresh process per case. Compare the median tokens/s after two warmups,
peak pool used and reserved MiB, and separately sampled device memory. Check
loss and gradient norm against the corresponding run without checkpointing
at every step. Investigate any divergence before training. Stop on allocation
failures, nonfinite values or missing fused pairs. Keep enough free memory for
the desktop and validation. Only enable recomputation where the saved memory
buys useful context or batch size.

For a quality comparison, initialize dense and hybrid arms from the same
weights with `--init-from`, reset both optimizers and match training tokens,
data order and learning rates. Use the desired attention flags explicitly
on each arm. Track held-out Rust loss, completion and compile rates, and
tests that require linking a distant declaration to a use more than 512 tokens
later. Compare against nearby declarations to isolate long-range regressions.
Run grouped queries separately from scratch against a fresh dense control.

## Checkpoint compatibility

Dense v1 and looped v2 archives keep their original configuration format.
Explicit attention settings use v3 with an `attention` object in the model
configuration. The trainer records FFN checkpointing in optimizer metadata.
Resume requires matching options. A fresh optimizer via `--init-from` can
change the window schedule when the base configuration, KV head count and
tokenizer match. Scoring and cached generation read the saved policy.
