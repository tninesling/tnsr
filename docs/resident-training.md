# Resident training

Issue [91](https://github.com/tninesling/tnsr/issues/91) moves parameters, gradients
and optimizer state to CUDA. The first stack layer supplies shared, revisioned
`ParameterStorage` and a PTX source upload cache.

`Parameter`, expression nodes and graph nodes share the same storage. A host
read takes a guard and synchronizes any pending device reader once. Mutable
access advances the revision when the guard drops. CPU SGD/Adam therefore
invalidate PTX uploads through the same path as `Parameter::set_values`.
Constants use their immutable allocation identity; parameters use identity and
revision, including the storage identity when an explicit parameter ID is reused.

A device owner publishes an expected revision and an owning readback callback.
Publication fails if another writer changed the parameter. Publishing another
device write replaces the pending reader without downloading the old value.
Readers retain ownership of the latest device allocation after a training
session drops. Failed downloads remain retryable. Revisions are wrapping u64
counters; callers must serialize writers and never perform 2^64 mutations
between cache checks.

Normal `Parameter::values`, CPU execution, inference uploads and named-parameter
archive saves all use synchronized host guards. They cannot silently return or
serialize an obsolete host copy. Resident training avoids those reads while
working on the device; explicit host observation is a synchronization boundary.

The graph node's public `data` field now uses `Arc<ParameterStorage<D>>` instead
of `Arc<Mutex<Vec<D>>>`; its `lock` method returns a version-tracking guard and a
contextual error. This is the source-level compatibility change needed to track
mutations through existing graph/optimizer access as well as `Parameter` methods.

Validation includes lazy/retryable readback, superseded publications, revision
conflicts, host mutation, CPU optimizer invalidation, reused IDs with distinct
storage and repeated CUDA executions with no unchanged source uploads. The
first layer passes 182 CPU / 349 all-feature CUDA-required tests and clippy.

## Resident Adam owner

`ptx::resident::ResidentAdam` registers nonempty f32 parameters with explicit
`AdamGroup` indices. Shared references to the same storage/group are deduplicated;
conflicting IDs/groups are rejected. `executor()` creates compatible model
executors with strict-order reductions on the owner's context.
`executor_with_reduction_mode(PtxReductionMode::DeterministicTree)` explicitly
permits fixed warp/block f32 reduction trees, including standalone reductions.
This changes accumulation order, while keeping storage and Adam state f32.
Each interval calls `begin_step()`, then
`accumulate()` for each weighted-loss microbatch, then `step(max_grad_norm)`.
The loss graph supplies transition weighting; accumulation adds each logical
gradient exactly once through its general virtual index map on CUDA.

Choose the decay rule when constructing the owner. The original constructors
add `weight_decay * weight` to the clipped gradient before updating moments.
`ResidentAdam::new_adamw_with_graph_replay` uses the clipped gradient alone
for both moments and subtracts `learning_rate * weight_decay * weight`
from the old weight separately. This applies to standalone and batched
updates. Set decay to zero for groups such as normalization scales. The
experimental borrowed BF16 gradient source and BF16 master shadows use
specialized Adam kernels and are unavailable with AdamW. The
[rotary decoder probe](../examples/rotary_decoder_probe.rs) demonstrates
mixed BF16 training with FP32 gradients and AdamW.

The owner imports host edits once at the next interval, retaining moments as an
in-place host edit would. Edits during accumulation/update are rejected. Writers
must be serialized. New owners start fresh moments; named model archives export
model weights, not resumable optimizer state. `gradients()` and `moments()` are
explicit diagnostic downloads; normal updates return only small status values.

Norm reduction uses an explicit deterministic f32 tree over padded flat gradient
storage. It can differ slightly from the old host f64 norm; clipping and named
gradients/weights pass the existing real-model tolerances. Forward/backward
matmul and reduction policies remain those selected on the model executor.
Unrepresentable/nonfinite f32 norms are rejected. Adam uses f32 moments and
`sqrt.rn.f32`; first/second bias correction, epsilon, L2 decay and separate group
rates match the host algorithm. Learning-rate changes retain state/timestep.

Weights and moments are staged in distinct allocations. A device finite check
over every staged weight/moment must pass before publication; a failed check
leaves previous weights, moments and timestep intact. Publishing a successful
update installs owning lazy readers in shared storage. Saved weights, cached
inference, CPU reads and reads after owner destruction therefore see current
values. This layer uses fresh staged storage; stable-address replay is issue 93.

Host-provided index inputs and immutable constant indices are checked from known
host values, avoiding per-operator device readbacks. Weak allocation identity and
per-execution facts prevent stale validation across updates or pooled reuse.
Computed device indices retain the original checked fallback.

The forty-five CUDA trainer uses this owner by default. The CPU path retains the
host optimizer. Full shared/separate-critic two-step PPO comparisons pass, as do
182 CPU / 354 all-feature CUDA-required tests and clippy. Focused lifecycle tests
also pass after the module split. See [measurements](training-resident-performance.md).

## 8-bit optimizer state

The CUDA trainer and decoder probe accept `--packed-moments` with AdamW
or Muon. It can be combined with [native FP8](fp8-training.md) for eligible
projections. Keep the flags unchanged on resume. The default uses FP32
state. Compare memory and tokens per second on the target model because
packing, unpacking and scratch storage have a cost.

Each tensor starts a new block of 256 elements. AdamW stores signed int8
first moments and unsigned uint8 variances, with a separate FP32 scale
for each block of each moment. A full block takes 520 bytes instead of
2,048. A partial block pays for scales and word padding. Muon uses only
the signed velocity for its selected parameters. Master weights and
update math stay FP32. The update uses the new moments before rounding
them for the next step. The native checkpoint stores the exact U32 words
and FP32 scales so restart adds no rounding.

For a CPU graph, use `tnsr::optimizer::AdamW8bit`. Zero weight decay gives
Adam. Construct it once per model and reuse it across steps.

```rust
use tnsr::training::{AdamGroup, AdamW8bit};

let mut optimizer = AdamW8bit::with_group(AdamGroup {
    weight_decay: 0.01,
    ..AdamGroup::new(0.001)
})?;
// After computing gradients for each step
let update = optimizer.step_clipped(&graph, &gradients, 1.0)?;
let moment_bytes = optimizer.storage_bytes();
```

Use `step` to omit clipping. The CPU optimizer stages the whole update
before publishing. The reported bytes cover resident codes and scales
only. See [CPU QAT](quantization-aware-training.md) for checkpointed
training with packed Adam.

### Fused packed AdamW on CUDA

Use `--fused-packed-adamw` on the decoder probe or `rust_agent train`.
The flag implies packed storage. The API entry point is
`ResidentAdam::new_fused_packed_with_graph_replay`. An AdamW parameter
now needs one launch for the update and block health flags. The staged
`--packed-moments` path uses two decodes, one update, two encodes and
two scale checks per parameter. Global norm and final health reductions
remain separate in both cases.

Each warp handles 256 elements, with eight per lane. It decodes signed
momentum and unsigned variance into registers, applies clipping, bias
correction and decoupled weight decay, then reduces the new peaks and
packs the next state. Inactive lanes participate with zero values.
Invalid weights, nonfinite moments and unrepresentable scales fail the
health reduction before publication. CUDA requires nonempty allocations,
so the four unused FP32 moment buffers take 16 bytes of logical payload
in total for pure fused AdamW. In a hybrid update, Muon still needs
workspace for the largest selected velocity matrix.

The packed words and scales retain their existing layout. The fused
kernel uses explicit round-to-nearest FP32 arithmetic, including division.
The staged kernel uses approximate division. The trainer records
`adamw_update=fused_rn_v1` and requires the same mode on resume.
For an intentional change start from the weights with fresh optimizer
state in a new directory. Existing checkpoints retain their prior modes.

Offline tests execute the generated Tile IR against the CPU packed AdamW
reference for five updates at sizes 1, 31, 32, 33, 255, 256, 257 and 521.
They check weights, codes, scales, health and single writes including tails.
The SM89 assembler reported 49 registers per thread and no spills for the
four tested specializations. The [verification procedure](fp8-training.md#hardware-verification)
also checks device restart and recovery from a failed update.
