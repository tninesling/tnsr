# Tnsr workspace

Existing applications can keep using the [tnsr facade](../src/lib.rs).
It re-exports the same Rust types used by each package. Passing a graph
between packages requires no conversion or allocation. The facade re-exports
[Runtime](../crates/tnsr-runtime/src/lib.rs) for automatic CPU or CUDA selection.

## Where to make a change

| Package | Main modules | Responsibility |
| --- | --- | --- |
| [tnsr](../src/lib.rs) | `runtime`, `training`, `ptx`, public re-exports | Stable imports and feature selection |
| [tnsr-core](../crates/tnsr-core/src/lib.rs) | `tensor`, `graph`, `alloc`, `parameters`, `data` | Tensor expressions, exact indices, autograd, graph rewrites, checkpointing, pooled buffers and CPU execution |
| [tnsr-compiler](../crates/tnsr-compiler/src/lib.rs) | `ExecutionPlan`, `PlanningTarget`, `fusion_cost`, `lowering` | Discover regions, repair cycles, track value lifetimes, score alternatives and lower selected steps |
| [tnsr-tile](../crates/tnsr-tile/src/tile/mod.rs) | `graph`, `ir`, `access`, `layout`, `scalar`, regions and schedules | Lower a tensor graph to Tile IR, validate layouts, choose schedules and describe memory access |
| [tnsr-ptx](../crates/tnsr-ptx/src/lib.rs) | `types`, `instructions`, `codegen`, `KernelAliases` | Typed PTX instructions, module assembly and equivalent kernel detection |
| [tnsr-runtime](../crates/tnsr-runtime/src/lib.rs) | `Runtime`, `alloc`, resource controls | Backend selection, typed execution, allocation counters, pool management and replay metrics |
| [tnsr-training](../crates/tnsr-training/src/lib.rs) | `optimizer`, `mixed`, `memory`, `resident` | SGD, Adam, precision settings, buffer reuse planning, optimizer layouts, clipping and checkpoint validation |
| [tnsr-cuda-kernels](../crates/tnsr-cuda-kernels/src/lib.rs) | `attention`, `decoder`, `linear`, `norm`, `optimizer` | Build Tile IR for NVIDIA kernels using shapes, layouts and numeric policies |
| [tnsr-cuda](../crates/tnsr-cuda/src/ptx/mod.rs) | `ptx::graph`, `plan`, `executor`, `linear`, `mixed`, `resident`, `kv_cache` | NVIDIA scheduling, Tile IR instruction selection, device storage, launches, capture, replay, resident updates and decoding |
| [tnsr-nn](../crates/tnsr-nn/src/nn.rs) | `activations`, `rotary`, `rotary_decoder`, `kv_cache` | Layers, losses, rotary and GPT models, and the public GPT decoder session |
| [tnsr-lm](../crates/tnsr-lm/src/lib.rs) | `preset`, `checkpoint`, `ModelConfig`, `Decoder` | Model sizes, logical layer policies, grouped queries, windows and FFN checkpoint selection |
| [tnsr-inference](../crates/tnsr-inference/src/lib.rs) | `cache`, `linear`, `Decoder` | Batch-one CPU inference for the rotary decoder, packed projections and bounded KV rings |

## Dependencies

Arrows point to normal dependencies within the workspace. Dashed edges
show optional feature dependencies. The Rust agent example uses
the last two libraries as development dependencies of the facade.

```mermaid
flowchart TB
    facade[tnsr] --> core[tnsr-core]
    facade --> nn[tnsr-nn]
    facade --> compiler[tnsr-compiler]
    facade --> tile[tnsr-tile]
    facade --> runtime[tnsr-runtime]
    facade --> training[tnsr-training]
    facade -. ptx .-> ptx[tnsr-ptx]
    ptx --> tile
    training --> tile
    training --> core
    runtime --> core
    compiler --> tile
    compiler --> core
    facade -. cuda .-> gpu[tnsr-cuda]
    lm[tnsr-lm] --> nn
    infer[tnsr-inference] --> nn
    lm --> core
    infer --> core
    nn --> core
    nn -. cuda .-> gpu
    nn -. cuda .-> tile
    runtime -. cuda .-> gpu
    gpu -. cuda .-> kernels[tnsr-cuda-kernels]
    kernels --> core
    kernels --> tile
    gpu -. cuda .-> ptx
    gpu -. cuda .-> training
    gpu --> compiler
    gpu --> tile
    gpu --> core
    tile --> core
```

The core owns a few canonical expressions, including SiLU and layer
normalization. Both model construction and kernel matching use these
expressions. This keeps CUDA independent of higher-level neural network
code during normal builds. CUDA tests use neural network models as fixtures.

The tile crate has no CUDA driver dependency. Its `cuda` feature enables
scheduling and lowering hooks, including NVIDIA-specific layouts and
resource policies. A future backend can consume the same graph and reuse
the applicable IR passes. It will still need its own target capabilities,
code generation and execution.

The GPT decoder keeps its original `tnsr::nn` API. Its session validates
shapes, parameter revisions and cache capacity. The CUDA crate owns the
compiled programs and their device buffers. The separate rotary decoder in
`tnsr-inference` has different weights and cache semantics. See the
[context experiments](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/docs/rust-agent-context.md) for the window and grouping
options.

## Using the three execution packages

- **PTX**. Use `tnsr-ptx` directly or enable `tnsr/ptx` to build and render
  `Function` and `Module` values on a host without CUDA. `tnsr/cuda` also
  exposes these types and adds `PtxGraph`, `PtxExecutor` and driver types.
  The [writer](../crates/tnsr-ptx/src/codegen.rs) formats instructions.
  The [CUDA backend](../crates/tnsr-cuda/src/ptx/graph.rs) chooses which
  instructions implement each Tile IR operation.
- **Runtime**. Use `tnsr_runtime::Runtime` or `tnsr::Runtime`.
  `reset_stats()` resets allocation counters, while `clear_pool()` drops
  unused buffers. Live outputs remain readable. `replay_metrics()` is
  available with CUDA and returns `None` for a CPU executor.
- **Training**. Use `tnsr_training::Adam` or the existing
  `tnsr::optimizer::Adam`. The [state layout](../crates/tnsr-training/src/resident/layout.rs)
  assigns a single range to each tied parameter. The backend supplies the
  reduction width and alignment. Slot planning uses opaque storage IDs.
  `tnsr::training` also exports `ResidentAdam` and `MixedExecutor` with CUDA.
  Existing `tnsr::ptx::resident` and `tnsr::ptx::mixed` imports still work.

The CUDA executor owns streams, captured graphs, device pointers and their
lifetimes. Training plans contain no driver handles. A backend can validate
a checkpoint or plan temporary storage without a device allocation.

## CUDA kernels and execution

The [kernel library](../crates/tnsr-cuda-kernels/src/lib.rs) builds Tile IR
without a CUDA context. It uses NVIDIA schedules from `tnsr-tile/cuda` and
forbids unsafe Rust. It has no driver, PTX writer or executor dependency.
Applications can continue using the existing `tnsr` API.

| Kernel family | What the builder receives | What CUDA still owns |
| --- | --- | --- |
| [Online attention](../crates/tnsr-cuda-kernels/src/attention.rs) | Head and sequence dimensions, causal window, read layout, transport and statistics storage | Pair recognition, alignment checks, resource limits and fallback |
| [Packed gradient stores](../crates/tnsr-cuda-kernels/src/attention/backward/packed.rs) | Output shape, three window positions and the original addition tree | Proving that the matched QKV views are safe to replace |
| [Decoder](../crates/tnsr-cuda-kernels/src/decoder.rs) | KV capacity, chunk size, partitions and storage type | Cache storage, live prefix, stream and launch arguments |
| [Conversion](../crates/tnsr-cuda-kernels/src/linear.rs) | Storage types, element count and accumulation mode | Matching source and destination bindings |
| [Gradient norm](../crates/tnsr-cuda-kernels/src/norm.rs) | Gradient view and parameter range | Repair row selection and second reduction |
| [Optimizer](../crates/tnsr-cuda-kernels/src/optimizer.rs) | Gradient views, parameter ranges, moment layout and decay mode | Live state, update order and checkpoint publication |

For example, the [prefill builder](../crates/tnsr-cuda-kernels/src/decoder/prefill.rs)
derives its grid and IR from the same query tile height. The
[CUDA adapter](../crates/tnsr-cuda/src/ptx/kv_cache/prefill.rs) converts the
dimensions into a driver launch configuration. The builder can validate a
shape and generate a kernel before allocating device memory.

Automatic fusion decisions remain in `tnsr-compiler`. The kernel library
covers the families above. Specialized matrix schedules, layer norm pairs,
SwiGLU pairs and vector Adam still have builders alongside CUDA dispatch.

## How fusion reaches a kernel

The example below runs on the host with the default features. The compiler
can plan and lower the graph without loading a driver.

```rust
use tnsr::{compiler::{ExecutionPlan, AnalyticalFusionScorer}, graph::TensorGraph, tensor::TensorExpr};

fn inspect() -> anyhow::Result<()> {
    let x = TensorExpr::input("x", vec![4, 8]);
    let w = TensorExpr::input("w", vec![8, 6]);
    let bias = TensorExpr::input("bias", vec![4, 6]);
    let graph: TensorGraph<f32> = (x.matmul(w) + bias).relu().into();
    let mut plan = ExecutionPlan::build(&graph)?;
    plan.select_fusion(&graph, &AnalyticalFusionScorer::default())?;
    let tiles = plan.lower(&graph)?;
    assert_eq!(tiles.matmul_region_kernels.len(), 1);
    assert_eq!(plan.matmul_regions()[0].epilogue_operations.len(), 2);
    Ok(())
}
```

1. Core represents matrix multiplication, addition and ReLU as three graph
   operations. Its optional `fusion` feature enables a separate unary-chain
   rewrite. Automatic region planning works with that feature off.
2. The [compiler](../crates/tnsr-compiler/src/plan/regions.rs) identifies a
   matrix region with two operations applied to its output. It can compare
   a single kernel with a split that writes an intermediate buffer.
   `fusion_decisions()` exposes estimates for each alternative. A backend
   can implement `FusionScorer` to change how it ranks the choices.
3. [Lowering](../crates/tnsr-compiler/src/lowering.rs) uses the selected
   steps to populate Tile IR. The original graph remains available for
   differentiation. Pass the same graph to planning, scoring and lowering.
4. [CUDA](../crates/tnsr-cuda/src/ptx/plan.rs) supplies dispatch limits,
   chooses target schedules and compiles the resulting tiles to PTX.
   Existing `tnsr::ptx::PtxExecutionPlan` users can inspect the shared
   plan through `as_plan()`. The `tnsr::tile` cost-model imports remain
   available through the facade.

`ExecutionPlan::build` uses serial reductions and strict F32 matrix
accumulation. For another target, implement `PlanningTarget` and use
`build_for`. The target supplies a batch limit, a deterministic reduction
schedule and optionally a matrix schedule. Online normalization is an
explicit pass after fusion selection. The default cost estimates still
assume GPU launch geometry and the Tile crate retains NVIDIA-specific
schedule helpers. A new backend will need its own calibration and codegen.

## Checks

```sh
cargo check --workspace --no-default-features
cargo test --workspace
cargo test -p tnsr-compiler --no-default-features
cargo test -p tnsr-cuda-kernels --no-default-features
cargo test -p tnsr-ptx -p tnsr-runtime -p tnsr-training --no-default-features
cargo test -p tnsr --no-default-features --features ptx --test core_boundaries
cargo tree -p tnsr-compiler -e normal --depth 1
cargo check --workspace --all-targets --features cuda
cargo clippy --workspace --all-targets --all-features --no-deps -- -D warnings
cargo tree -p tnsr-inference -e normal --depth 2
cargo tree -p tnsr-cuda --features cuda -e normal --depth 2
```

Use `cargo test -p tnsr-core` for an isolated CPU engine check.
The [package boundary tests](../tests/core_boundaries/main.rs) exercise
the facade, layers and execution together. The allocation budget test
has its own binary because its counters cover the entire process.

To check CUDA planning on the host without initializing a device, run
`cargo test -p tnsr-cuda --features cuda --lib streaming::tests::window::`.
The full CUDA suite requires a free device. The standalone `fuzz` package
depends directly on `tnsr-core` and retains its own lockfile.
