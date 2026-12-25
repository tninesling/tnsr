# Kernel specialization and compiler coverage

The first target is contiguous FP32 pointwise training. A forward value and
its input gradients can share intermediates. A planner can save a value for
backward or reconstruct it from the inputs. Compare complete forward and
backward schedules because a cheaper forward pass can make backward costlier.

| Family | Current specialization | Reusable compiler building block | What a replacement must preserve |
| --- | --- | --- | --- |
| SwiGLU | [Explicit FP32 pair](../crates/tnsr-tile/src/tile/swiglu.rs) and [mixed CUDA matcher](../crates/tnsr-cuda/src/ptx/mixed/swiglu_pair.rs) | [Pointwise regions](../crates/tnsr-tile/src/tile/region.rs) and [fusion scoring](../crates/tnsr-compiler/src/fusion_cost.rs) | Primitive autodiff operand order, masks and escaping outputs. Mixed training also needs BF16 rounding boundaries and replay lifetimes. |
| LayerNorm | [Paired rows](../crates/tnsr-cuda/src/ptx/mixed/layer_norm_pair.rs) | [Reduction regions](../crates/tnsr-tile/src/tile/reduction_region.rs) | Reduction order and access to normalized values for parameter gradients. |
| Adam and Muon | [Update and health kernels](../crates/tnsr-cuda-kernels/src/optimizer.rs) and [Muon stages](../crates/tnsr-cuda-kernels/src/optimizer/muon.rs) | Multiple pointwise outputs and reductions | Clipping and the health check before publishing any weights or moments. Matrix products remain separate. |
| Softmax and indexed loss | [Attention normalization](../crates/tnsr-cuda/src/ptx/mixed/attention_softmax.rs) and [loss rows](../crates/tnsr-cuda/src/ptx/graph/indexed_loss.rs) | [Online normalization recognition](../crates/tnsr-compiler/src/plan/online.rs) | Masks, valid indices, nonfinite behavior and the selected reduction policy. |
| GEMM | [NT128 with bias](../crates/tnsr-cuda/src/ptx/mixed/nt128_bias.rs) | [Matrix regions](../crates/tnsr-tile/src/tile/matmul_region.rs) and [schedules](../crates/tnsr-tile/src/tile/matmul_schedule.rs) | Layout, alignment, accumulator precision and device resource limits. |
| Streaming attention | [Windowed training pairs](../crates/tnsr-cuda-kernels/src/attention.rs) and [decoder scans](../crates/tnsr-cuda-kernels/src/decoder.rs) | [Normalized scan lowering](../crates/tnsr-tile/src/tile/normalized_schedule.rs) | Causal ranges, running statistics, synchronization and both gradient paths. |

## Comparing SwiGLU implementations

Build the [probe](../examples/swiglu_training_probe.rs) in each worktree.
Use two builds with the same compiler, features and optimization level.
The default comparison checks the ordered input/output dtypes, logical
extent and leading bounds checks on the host. A build with CUDA support
also permits offline PTX emission without opening a device context.

```sh
cargo build --release --locked --features cuda --example swiglu_training_probe
python3 -m integrations.kernel_research.compare_swiglu \
  "$REFERENCE_PROBE" "$CANDIDATE_PROBE" --require-identical-ptx
python3 -m unittest integrations.kernel_research.test_compare_swiglu
```

For two routes in one build, supply the same executable twice and pass
the alternate route with `--candidate-arg=--generated` when available.
Use `--ptx` instead of `--require-identical-ptx` to record differences
when instruction selection intentionally changes. The comparator prints
one JSON record per shape and exits nonzero on a failed check. Offline
checks alone cannot establish numerical parity or performance.

Only add `--gpu` on an exclusive GPU turn. Each probe checks forward and
both gradients against primitive autograd before and after CUDA graph
capture. Compare the fused pair in each build. For each shape, require
reference median time divided by candidate median time to be at least
0.95, with no increase in preallocated tensor bytes. This measures
resident activation pairs. Before retiring a specialization, check peak
allocator use and end-to-end training separately, and confirm the change
reduces specialized implementation code.
