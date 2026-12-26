# Safetensors checkpoint migration

## Implementation and release status

The [inference plan](inference-and-model-io.md) started at `1afd4b3`.
New Rust LM, persistent GRPO, Forty-Five PPO, GPT infill, coding-agent
and transformer benchmark outputs use Safetensors. Existing
[named archives](parameter-archive.md) remain readable. Keep each new
generation in its own directory, separate from logs and evaluation files.
Readers verify the descriptor and its exact payload set before restore.
External tokenizer files still use the original digest.

The read-only inventory of the original data directory and tracked
fixtures found 134 original checkpoints totaling 150,308,847,732 bytes.
A second scan with the hardened converter matched every fingerprint. For
the 17 links reported by that scan, the 15 directory targets were explicitly
scanned using their resolved paths. The other two links were a log and a
JSONL data file. Host paths and individual hashes stay in local reports.

| Original family | Count | Verification performed |
| --- | ---: | --- |
| Rust LM | 123 | One real step converted into a disposable directory and compared exactly. CPU tests cover dense conversion and a packed next update with AdamW and mixed Muon. |
| Forty-Five | 8 | Both tracked tiny models converted. Six other copies were inventoried. The parity tests load the new [weights](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/forty_five/fixtures/safetensors) and use the original JSON oracles. |
| Coding agent | 2 | Both model-only archives compared exactly in disposable directories. |
| GPT infill | 1 | Real model, state and both moment sets compared exactly. A reduced CUDA fixture also matched the next update. |

Persistent GRPO and the transformer benchmark were tested on separate
fixtures. GRPO's legacy, converted and uninterrupted CPU updates agreed,
including the post-update checkpoint. The coordinator checks the parent
identity before accepting the next round. The benchmark preserves parameter
order. Conversion reports mark `resume_replay` as separate because an exact
payload check alone cannot establish next-update parity.

**Retirement remains blocked.** The inventory is larger than available
space for a second complete copy on this host. No active path was changed.
The CUDA checks below exercise disposable fixtures. Each active run still
needs its own verified conversion and replay. Keep the original files and
converter until the checklist below is complete.

## CUDA fixture verification

The following release checks use a single RTX 4080 and temporary
checkpoints. Run them serially from the workspace root.

```sh
export TNSR_REQUIRE_CUDA=1
cargo build --manifest-path ../rust-agent/Cargo.toml --release --locked --features cuda --example rust_agent
(cd ../rust-agent && python3 -m integrations.rust_agent.qualify target/release/examples/rust_agent)
cargo test --manifest-path ../rust-agent/Cargo.toml --release --locked --features cuda --example rust_agent -- --ignored --test-threads=1
cargo test --manifest-path ../rust-agent/Cargo.toml --release --locked --features cuda --example coding_agent infill_cuda_next_step_restart_parity -- --ignored
cargo test --manifest-path ../forty-five-integration/Cargo.toml --release --locked --features cuda --example forty_five_worker resident_restart_restores_both_adam_groups_and_schedule
```

- The Rust LM trainer's step-two model, config and state matched after a
  process restart. Both Adam moment sets matched exactly in this run, with
  the existing absolute limit of 1e-9. Generation, cumulative training time,
  incompatible-resume rejection and shard corruption checks also passed.
- Persistent GRPO matched the uninterrupted two-step reference within its
  existing CUDA tolerance. The persistent worker also matched resumed
  execution across different padding widths. The rewarded log-odds check
  passed.
- The GPT infill test uses one layer, a width of eight and a synthetic
  256-token window with the training sampler, loss and resident Adam.
  Legacy and Safetensors restores matched uninterrupted training exactly
  on the next loss, gradient norm, state, weights and both moment sets.
  This comparison uses fresh models and optimizers within one process.
- Resident PPO restored both Adam groups and the schedule exactly on
  `tiny`. The subsequent update matched the existing
  [CUDA bounds for repeated embedding IDs](framework-qualification.md#correctness-checks).
  A separate CPU test preserved all 3,481 score-prior probabilities through
  both model-only and training checkpoints. The uninterrupted and resumed
  next updates produced identical checkpoint identities.

## CPU fixture verification

Run from the workspace root with Rust 1.90, default features and no CUDA.

```sh
cargo test --locked -p tnsr-io
cargo test --manifest-path ../forty-five-integration/Cargo.toml --locked --example forty_five_worker safetensors_cold_restart -- --nocapture
```

The [restart test](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/forty_five/ppo/checkpoint/migration.rs) writes
both formats after Adam step two and schedule update one. A new process
verifies the legacy four-file checksum, restores the trainer, exports a
Safetensors bundle and takes step three. A second new process resumes that
bundle and repeats the same step. Both runs use the same saved batch as the
uninterrupted reference. This tests optimizer recovery. The legacy PPO
checkpoint contains no game sampler or environment RNG state.

| CPU fixture | Model tensors | Adam tensors | Step 3 loss | Pre-clip gradient norm |
| --- | ---: | ---: | ---: | ---: |
| `tiny` | 70 | 140 | 0.11726602390863494 | 760.6621015982713 |
| `tiny-separate` | 89 | 178 | 0.022650351331006513 | 334.66937108091366 |

On Linux x86-64 the three paths produced byte-identical bundles at both
steps. All metrics, gradient norm, clip scale, schedule update two and both
learning rates matched exactly. The upstream Rust Safetensors reader also
checked every model and Adam tensor's name, shape, dtype and bytes against
the live trainer. The [codec tests](../crates/tnsr-io/src/codec.rs) read a
separate Python-generated FP32/U32 fixture.

## Current interfaces

- [`tnsr-io`](../crates/tnsr-io/src/lib.rs) provides `decode` and `encode`
  for dense FP32, U32, FP16 and BF16. Training uses FP32 and packed U32.
  `TensorSource::view` returns a shared immutable
  `TensorView`. `Snapshot::capture` detaches canonical FP32 parameters.
  `Snapshot::load_weights` creates fresh parameters and restores tied handles.
- [`Bundle::publish`](../crates/tnsr-io/src/bundle.rs) verifies a staged
  generation and uses atomic no-replace rename on Linux and macOS. Other
  platforms return an error. `Bundle::open` checks the entire file set.
  `Bundle::resume` additionally requires training state and the expected
  application. Trainers validate the configuration, settings, groups and
  optimizer semantics before using the result.
- The v1 descriptor has separate `model` and optional `optimizer` layouts.
  Each has `groups` keyed by canonical name, optional `aliases` mapping
  additional names directly to canonical names, and optional `order` listing
  all canonical names once. Each `files` entry has `length` and `sha256`.
  The native v1 implementation uses external tokenizer files. Packed Adam
  stores U32 words and FP32 scales directly.

## Rollout contract

1. Build a standard reader and writer, plus a temporary converter. Prove
   cold-restart parity on fixtures. Keep the current format readable during
   migration and teach the active consumers to read the new format first.
2. Switch the default for all new checkpoints to Safetensors. Stop writing
   the legacy format. Keep a working import path for existing runs.
3. Import each existing checkpoint, re-export it into a fresh destination
   and verify both content and resume behavior. Switch active paths only
   after their owner has finished writing and verification succeeds.
4. Record the last working converter commit and recovery command in the repo.
   Remove the custom codec, fallback readers, converter and legacy-only glue.
   Retain the original checkpoint files outside the active paths. Deleting
   data is a separate decision.

A conversion changes the container. It must never change precision, initialize
missing moments, reset the learning rate, infer a new training cursor or
quietly turn a failed resume into a fresh run.

## Checkpoint format

Use the upstream [Safetensors format](https://github.com/safetensors/safetensors#format)
and Rust library. Keep model and optimizer tensors in separate standard files.
Keep application metadata in UTF-8 JSON. Safetensors already describes names,
dtypes, shapes and offsets. Avoid a second tensor index in JSON.

| File | Contents |
| --- | --- |
| `model.safetensors` | One entry per canonical model parameter, in its original precision. Native training exports start with FP32. |
| `config.json` | Model family and complete architecture configuration, including loop, attention and tokenizer conventions where applicable. |
| `optimizer.safetensors` | Required for resume. Stable names join moments to model parameters. |
| `state.json` | Required for resume. Versioned application state, optimizer settings and progress. Preserve any state supplied with a model-only export as provenance. |
| `tokenizer.json` | Optional local copy. For external tokenizers retain and enforce the original digest. A missing required tokenizer blocks text generation or training. |
| `checkpoint.json` | Bundle schema, kind, application, tensor groups, aliases if any and an exact file-to-length-and-SHA-256 map for all payloads. |
| `checkpoint.sha256` | SHA-256 of the exact bytes of `checkpoint.json`. Exclude this file and the descriptor itself from the payload map. |

Use a distinct schema identifier such as `tnsr.safetensors.v1`. Application
versions remain independent. The descriptor's `kind` is `training` or
`weights`. Its `application` selects an explicit schema such as `rust-lm`,
`rust-grpo`, `forty-five-ppo`, `gpt-infill` or `named-model`. Store a
name-to-group map. Preserve meaningful order separately for consumers that
depend on it. For tied weights serialize the canonical tensor once and
restore aliases to the same parameter handle. Never persist process-local IDs.

Use the descriptor digest as bundle identity. Keep the model file digest
separate for consumers tracking the policy weights. A file checksum detects
corruption and accidental mixing. It does not prove who produced a file.
A model from outside tnsr can lack this descriptor. Route it through the
explicit model import path, which cannot resume training.

### Resume decision

```mermaid
flowchart TD
    Input["Checkpoint directory"] --> Format{"Recognized layout?"}
    Format -->|Legacy during migration| Old["Validate old checksums and schema"]
    Format -->|Safetensors bundle| New["Validate descriptor and payloads"]
    Format -->|Ambiguous or corrupt| Fail["Return a diagnostic without mutating the model"]
    Old --> Kind{"Requested operation"}
    New --> Kind
    Kind -->|Load weights| Init["Bind parameters and start fresh state"]
    Kind -->|Resume| Can{"Complete compatible training state?"}
    Can -->|Yes| Resume["Restore optimizer, schedule and cursor together"]
    Can -->|No| Fail
```

Both validation steps reject errors immediately. After retirement the only
native checkpoint layout is the Safetensors bundle.

### Read, write and restore

- Build `tnsr-io` on top of `tnsr-core`. Keep `NamedParameters` as the FP32
  training container. Expose functions for reading named tensor views,
  exporting a detached snapshot and mapping validated views to parameters.
  Provide explicit `load_weights` and `resume` operations. The latter requires
  the trainer's application schema and matching run settings.
- Use the format marker to dispatch. A corrupt new checkpoint must fail
  even if legacy files are present. Reject mixed layouts, missing payloads,
  unexpected tensor names, invalid paths, duplicate entries, shape overflow,
  wrong groups or dtypes and non-finite training values. Validate all state
  before mutating a live model. Rebuild optimizer bindings by durable name.
- Capture weights, moments and metadata at the same completed update. Keep
  the [bounded writer](../crates/tnsr-training/src/checkpoint.rs). A clone
  of a parameter shares storage, so detach the values before the next update.
  Stage in a unique sibling directory, close and sync files, verify the
  descriptor, sync the directory and publish by same-filesystem rename to a
  fresh destination. Prevent concurrent replacement. Sync the parent where
  supported. Report background errors before success. On failure clean up
  only staging owned by this invocation.
- Preserve a trainer's current restart guarantees. If RNG or sampler state
  exists, retain it. Legacy runs that only record seed and cursor cannot
  recover additional historical RNG state. Document that limit per family.

## Migration map

| Existing producer | Import and verification rules |
| --- | --- |
| [Rust LM](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/rust_agent/checkpoint.rs) and [state](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/rust_agent/main.rs) | Join `model/`, `optimizer/` and `state.json`. Preserve step, active time, seed, row and token counters, data/split/tokenizer hashes, schedule, execution options and model version. Adam has first and second moments. Muon matrices have velocity only. Preserve mixed groups. |
| [Persistent GRPO](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/rust_agent/grpo/persistent.rs) | Verify the legacy `grpo.json` set first. Carry optimizer step, backend and policy settings. Preserve model-only rounds as `weights`. Update [worker identity checks](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/rust_agent/grpo.rs) and the coordinator together. A freshly converted directory has new file hashes. |
| [Forty-Five PPO](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/forty_five/ppo/checkpoint.rs) | Validate the existing four-file checksum with the old reader. The model is at the root. Extract trainer state from the optimizer manifest's config. Preserve policy/value groups, both Adam moment pairs, backend, settings, schedule update and optimizer steps. Plain inference archives remain weights-only. |
| [GPT infill](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/coding_agent/infill/checkpoint.rs) | Split the combined `model.*`, `first.*`, `second.*` archive, retain the `rust-infill-v1` state and validate the original GPT dimensions. Distinguish [model-only GPT](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/coding_agent/main.rs). |
| [Transformer benchmark](../examples/transformer_training_bench/model.rs) and other named archives | Preserve group labels and the benchmark's explicit original parameter order. Classify standalone model exports separately from resumable runs. Leave unrelated raw benchmark outputs and dataset manifests alone. |

### Exact packed optimizer migration

[Packed moments](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/rust_agent/checkpoint/packed.rs) in the legacy format split
each word into two finite FP32 values representing low and high 16-bit limbs.
Decode with the existing checks and reconstruct each word before export.
For each moment prefix `first` or `second` and parameter name, use

| Tensor | Dtype and shape |
| --- | --- |
| `<prefix>.words.<name>` | U32, length `ceil(elements / 4)`, low byte first |
| `<prefix>.scales.<name>` | F32, length `ceil(elements / 256)`, original bits |

Version the packing rule in optimizer metadata and bind each entry to its
original parameter shape. Preserve signed first moments, unsigned variances
and zero tail padding. Reconstruct via
[`QuantizedMoment::from_parts`](../crates/tnsr-training/src/quantized.rs).
Test odd sizes, block boundaries, zero scales, reserved codes and corrupt
padding. Never dequantize and requantize during a format conversion.
This encoding is independent of GGUF inference quantization.

## Conversion procedure

The temporary [converter](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/examples/tnsr-checkpoint/main.rs) is an
example in the sibling `tnsr-research` repository. Run the following commands
from that checkout with all [companion projects](companion-projects.md) present. It reuses the application schema checks.
Pass explicit directories. Inventory records symlinks as blocked and never
traverses them. For known data links include the resolved directory as
another root and reconcile the two records. Inventory creates a new output
file. Use explicit, fresh destinations outside every source tree.

```sh
TNSR_CONVERTER_REVISION="$(git rev-parse HEAD)" cargo build --locked --release --example tnsr-checkpoint
export PATH="$PWD/target/release/examples:$PATH"
tnsr-checkpoint inventory --root RUNS --output inventory.jsonl
tnsr-checkpoint convert --from OLD_STEP --to NEW_STEP --dry-run
tnsr-checkpoint convert --from OLD_STEP --to NEW_STEP
tnsr-checkpoint verify --source OLD_STEP --candidate NEW_STEP
```

1. **Inventory.** Scan explicit roots, including run archives, fixtures and
   external consumers. Group nested model and optimizer directories under
   their owning checkpoint. Record family, version, run, step, source path,
   size, digests, referenced tokenizer/data and intended destination. Skip
   incomplete staging directories. Flag unknown, active or corrupt sources
   and insufficient disk space. Keep host paths and real manifests local.
2. **Dry run.** Print the classification, required readers, missing files
   and projected space. Check existing checksums and all metadata invariants.
   Fingerprint the source before and after the read. Defer a changing run
   to a completed checkpoint boundary. Do not stop a running trainer.
3. **Convert.** Never overwrite the source or an unrelated destination.
   Write a new generation through the normal publisher. Support an idempotent
   rerun by re-verifying a previously completed matching destination.
   Log source identity, destination identity, converter revision and result.
4. **Verify.** Compare all tensors by logical name, dtype, shape, group,
   alias and exact bits after decoding. Compare normalized application state
   including packed words, scales and meaningful order. Verify each new
   generation in a fresh process. For every resumable family and active run,
   replay a known next update from the old and new versions on the same
   backend, using disposable output. Document any unavailable data or device
   as pending. Never advance production cursors during verification.
5. **Switch readers.** Update consumer paths and model references together.
   In particular, finish a GRPO round and restart its worker with a verified
   converted parent. Regenerate live references bound to old file digests
   from verified inputs. Keep old audit records and an old-to-new identity
   map. Never disable parent verification. Roll back with the recorded old
   paths and compatible binary if needed.

## Verified recovery revision

The working converter was rebuilt from clean commit
`c54b16af7cf2b1dc3ce53e8aa0d4a983f631a562`, package `tnsr`, example
binary `tnsr-checkpoint`. Its family adapters cover the migration map
above, including generic named weights with no recognized optimizer.
The last main revision with the complete converter and application sources
in this repository is `b3249e36d8a38f537a93fc091c937c2c8c7f406a`.

From a checkout of that commit, run the following with a fresh
`target/recovery` directory.

```sh
TNSR_CONVERTER_REVISION="$(git rev-parse HEAD)" cargo build --locked --release --example tnsr-checkpoint
cli=target/release/examples/tnsr-checkpoint
for name in tiny tiny-separate
do
    old=examples/forty_five/fixtures/$name
    new=target/recovery/$name
    "$cli" convert --from "$old" --to "$new" --dry-run
    "$cli" convert --from "$old" --to "$new"
    "$cli" verify --source "$old" --candidate "$new"
    diff -qr "$new" "examples/forty_five/fixtures/safetensors/$name"
done
```

Both recovered directories matched their tracked Safetensors copies byte
for byte. The same binary reverified all six disposable conversions in
the inventory report against unchanged source fingerprints and candidate
identities. These comparisons are separate from the CPU update tests.

## Release checks

Run the existing CPU tests on the baseline and repeat them against the new
writer. Extend each to cover loading a converted fixture. Add a separate
process test so that in-memory optimizer state cannot mask a restore bug.

```sh
cargo test --manifest-path ../forty-five-integration/Cargo.toml --locked --example forty_five_worker cold_restart_restores_both_adam_groups_and_schedule
cargo test --manifest-path ../rust-agent/Cargo.toml --locked --example rust_agent persistent_cpu_matches_two_uninterrupted_steps
cargo test --manifest-path ../rust-agent/Cargo.toml --locked --example rust_agent session_rejects_another_valid_grpo_checkpoint
cargo test --manifest-path ../rust-agent/Cargo.toml --locked --example rust_agent checkpoint::packed::tests
```

The four commands above passed at `1afd4b3` and with the migrated writers.
Run the additional conversion, corruption and next-update tests with

```sh
cargo test --manifest-path ../rust-agent/Cargo.toml --locked --example rust_agent checkpoint::migration
cargo test --manifest-path ../rust-agent/Cargo.toml --locked --example coding_agent infill_split
cargo build --locked --manifest-path ../tnsr-research/Cargo.toml --example tnsr-checkpoint
python3 ../tnsr-research/examples/tnsr-checkpoint/test_cli.py
```

| Gate | Required evidence |
| --- | --- |
| Standard format | Independent reader opens the model and optimizer. Rust loads a fixture produced outside tnsr. Validate FP32, U32, empty/invalid inputs and a nontrivial group mapping. |
| Exact conversion | No changed model or optimizer bits. Preserve all application state. Exercise both tied and independent parameters and both tiny PPO fixtures. |
| Next update | Compare uninterrupted, legacy restart and converted restart on identical inputs. Include loss, gradient norm, parameters, moments, scheduler, counters and subsequent checkpoint. Compare deterministic CPU results exactly. |
| CUDA qualification | Run the existing resident PPO and persistent GRPO tests and [Rust trainer qualification](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/rust_agent/qualify.py) with the new paths. Preserve existing tolerances, including the Rust fixture's Adam moment limit of 1e-9. Record backend, feature flags and actual results. A skipped test is pending. |
| Failure and recovery | Reject changed data, seed, backend, schedule, mismatched parents, swapped payloads, invalid packing and incomplete writes. Simulate writer failure and cancellation. A failed save leaves the prior generation usable. |
| Consumers | Exercise the [Forty-Five bridge](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/forty_five/export.py), policy export, [GRPO loop](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/rust_agent/rl/loop.py), evaluation, benchmark and qualification tooling. Check downstream projects before retiring the reader. |

Search for consumers that bypass the Rust loader. Start with
`git grep -nE 'weights[.]f32|manifest[.]json|NamedParameters::load|checkpoint[.]sha256|grpo[.]json'`.
Classify the hits. Some are unrelated dataset manifests, benchmark evidence
or historical documentation. Convert tracked model fixtures and update their
generators. Preserve historical results. Do not commit personal checkpoints,
machine paths or datasets.

### Retirement checklist

- [ ] All active writers use Safetensors. All active consumers and fixtures
      pass without the old format. The inventory has no unexplained gaps or
      failed conversions. Every blocked run has been resolved.
- [x] Build the converter from a clean, committed revision and use it to
      restore a saved legacy fixture. Record the full Git SHA, package and
      binary name, locked build command, supported families and verified
      recovery invocation in this document **before** removing any code.
      The design commit is not the converter revision.
- [ ] Remove all custom archive readers and writers, temporary format
      dispatch, converter, obsolete packed-limb encoding and legacy-specific
      application readers. Keep native parameter types and numerical tests.
      Replace legacy-only tests with Safetensors fixtures.
- [ ] Re-run CPU and qualified GPU restart checks on the final tree. Run
      workspace formatting, lint and test gates. Update the
      [parameter archive guide](parameter-archive.md) and examples.
- [ ] For any later discovery of an offline archive, use a detached worktree
      at the recorded converter SHA. Convert into a fresh location and
      validate with current tnsr. Keep the retired code out of the live tree.
