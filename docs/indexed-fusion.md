# Indexed fusion and contraction operands

The mixed CUDA planner can now combine elementwise arithmetic across slices,
joins, and layout changes. It plans the differentiated graph, so the same rules
apply to a forward transformation and the gradient of a completely different
one. The public tensor operations and differentiation rules are unchanged.

```rust
let options = MixedOptions {
    indexed_fusion: true,
    contraction_fusion: true,
    ..Default::default()
};
```

Pass these options to `MixedExecutor::new_with_options` for an ordinary mixed
graph or to `ResidentAdam::mixed_executor_with_options` for training.
The switches are independent and default to false. The underlying general
execution planner also handles narrow views along matrix-only paths.

## What gets fused

- `tnsr_compiler::indexed::plan` walks backward from storage boundaries and
  joins, stopping at unsupported operations or values with outside consumers.
  It leaves regions claimed by other passes alone. It bounds search at 128
  nodes, eight dimensions and 16 external arguments. It retains arithmetic
  order and records intermediate BF16 roundings explicitly.
- `tnsr_tile::tile::indexed_fusion` emits scalar operations indexed by output
  coordinates. Adjacent segments with a small common subdivision can share
  one thread and reuse reads. Other joins guard each branch before computing
  any address. A private shared-memory slot per lane implements intermediate
  BF16 rounding. A region can write several parts of one tensor. It does not
  yet support independent output tensors with different consumers.
- Matrix-only slices retain their original physical strides through reshape,
  permutation and transpose. A slice with any ineligible user stays materialized.
- `tnsr_compiler::matmul::producers` can additionally inline an exclusive
  BF16 binary operation or negation on either operand of a small contraction.
  The existing Tensor Core schedule still owns the reduction. Its synchronous
  operand loads evaluate the producer before storing BF16 into shared memory.
  The initial budget is M and N up to 64, K up to 256 and a batch grid of at
  most 65,535. Incompatible layouts, schedules or sharing retain the existing
  arithmetic and contraction programs.

The mixed planner extends input lifetimes through the new scheduled consumers.
Streaming attention, alternate attention pair schedules, layer normalization
pair rewriting, validation replay and native FP8 keep their existing schedules.
Use `kernel_labels()` to inspect the selected plans. An indexed pointwise region
has an `indexed fusion` label. Arithmetic operand staging uses `contraction
fusion`. A virtual matrix operand slice removes the standalone narrow kernel
and the matrix reads the larger physical shape directly.

## Validation

```sh
cargo test -p tnsr-compiler -p tnsr-tile --all-features --lib
TNSR_REQUIRE_CUDA=1 cargo test -p tnsr-cuda --features cuda --lib mixed::indexed_tests -- --test-threads=1
```

The device tests compare values, gradients, Adam moments and updated parameters
against the unmodified schedules. They check the kernel plans as well, so
falling back for every case cannot pass. Time repeated updates separately
from compilation and compare the same graph, weights and optimizer state.
