# Framework CUDA qualification

The integration includes upstream `8b94807`. The measurements below use a
single RTX 4080, serial GPU access, and the release build. They measure short
synthetic training steps and a frozen inference workload. They do not
establish model quality or end-to-end corpus throughput.

## Training memory and throughput

```sh
cargo build --release --locked --features cuda --example rotary_decoder_probe
target/release/examples/rotary_decoder_probe 1024 --model 126m \
  --streaming-swiglu --window 512 --global-every 4 --steps 15
```

The 125,854,464-parameter decoder used one 1,024-position row per step,
AdamW, 16 streaming attention pairs and 16 fused SwiGLU pairs. Rates use
12,288 positions divided by the total time for steps 4 through 15. The pool
column is the allocator's high-water mark. Process memory is the largest
sample from `nvidia-smi` for the probe PID, so it can miss brief spikes.

| Additional options | Positions/s | Pool MiB | Process MiB |
| --- | ---: | ---: | ---: |
| None | 17,178 | 4,581 | 4,914 |
| `--checkpoint-blocks 2` | 15,524 | 4,208 | 4,532 |
| `--packed-moments` | 15,312 | 3,340 | 3,666 |
| Both | 13,964 | 2,967 | 3,284 |

The two options together saved 35% of peak pool memory at a 19% throughput
cost in this run. Packed state provided most of the savings. It quantizes the
optimizer moments, so check validation loss across a longer run before
adopting it as a default. Multi-bucket training can retain several graphs.
Do not extrapolate this single-graph memory result to the whole trainer.

## Inference

The CUDA worker generated 128 responses in batches of 64 from a local
126M policy. The workload used 32 training prompts with four seeds each
and temperature 0.8. All 128 generated token sequences matched the frozen
cached CPU outputs. The largest absolute log-probability differences over
5,347 response tokens were 4.95e-5 for scoring the sampled actions under
the policy and 4.54e-5 for the reference checkpoint. Generation took 3.72 s
and reference scoring took 3.06 s, including process startup. These rates
are for batched rollouts and do not predict interactive latency.

## Correctness checks

* The CPU workspace passed 534 tests, with two ignored. The changed Python
  test modules passed 73 tests. Rustfmt and workspace Clippy with all
  targets and features passed.
* The release CUDA workspace sweep, excluding the separately exercised
  Forty-Five worker, passed 1,136 tests initially. Nine failed diagnostics
  passed on targeted reruns with the Tile test-support fix and retained PTX
  references. All 17 Forty-Five tests passed on the corrected worker.
  This count excludes opt-in tests and is cumulative across runs.
* CUDA restored the Forty-Five optimizer exactly. Both upstream and the
  integration branch showed tiny differences after the next update to
  embeddings with repeated indices. These use FP32 atomic adds. The test
  still requires exact pre-update restoration. On this fixture it permits
  absolute errors up to 1e-9 and 1e-14 for the first and second embedding
  moments after the CUDA step. Other moments must match exactly.
* A tied 512-token projection with repeated IDs and a masked 128-position
  row passed the dense versus chunked CUDA loss and gradient test. Its
  chunks contain 48, 48 and 32 positions. This checks the API in isolation.
* The default trainer resumed with byte-identical model weights and a maximum
  Adam moment difference of 9.31e-10. The packed AdamW and Muon checks
  covered invalid updates, recovery and restore. A separate two-step probe
  used 64/128 buckets, two lanes, three rows per update, one-block replay,
  asynchronous checkpoints, deferred readback and forward-only validation.
  Across two synthetic datasets, resumed losses matched uninterrupted
  training. The largest observed absolute model weight difference was
  7.46e-9. No long-run optimizer equivalence is implied.
* All 46 Rust agent tests passed with the opt-in cases enabled, including
  persistent GRPO and resumption across different padded batch widths.

## Separating activation replay from operation order

The 45M BF16 test compares the first unclipped gradients at 1,024 and 2,048
positions with dense attention and a hybrid 512-position window with every
fourth layer global. It exercises FFN replay and block intervals one and two.
The ordinary graph and the memory-saving checkpoint graph can group FP32
operations differently before BF16 rounding.

Holding the order of original operations fixed isolated the cause. All 12
replay comparisons matched the loss and every gradient bit when the control
used `checkpoint_reference()` to retain the activations in checkpoint order.
An independent experiment kept the ordinary graph order in both paths and
also matched all 12, but the 126M planner then estimated no memory savings
for two-block replay at 1,024 positions. The production schedules remain
unchanged.

Against the default schedule, losses matched exactly. The table shows
the L2 norm of the concatenated gradient difference divided by the L2
norm of the default gradient. Each row gave the same result for the
retained control and all three replay policies.

| Positions | Attention | Relative L2 difference | Largest absolute difference |
| ---: | --- | ---: | ---: |
| 1,024 | Dense | 0.521% | 3.447e-04 |
| 1,024 | Hybrid | 0.514% | 3.407e-04 |
| 2,048 | Dense | 0.521% | 1.718e-04 |
| 2,048 | Hybrid | 0.547% | 1.739e-04 |

Keep the replay policy fixed when reproducing an existing run. A change of
schedule can change the optimization trajectory even with identical losses
on the first forward pass.

## Repeating the focused checks

Use exclusive GPU access and set `TNSR_REQUIRE_CUDA=1` to surface missing
device access. Run the opt-in tests explicitly.

```sh
export TNSR_REQUIRE_CUDA=1
cargo test --release --locked --features cuda --test chunked_loss_cuda -- --ignored
cargo test --release --locked --features cuda --test ffn_checkpoint -- --ignored
cargo test --release --locked --features cuda -p tnsr-cuda muon -- --include-ignored --test-threads=1
cargo test --manifest-path ../forty-five-integration/Cargo.toml --release --locked --features cuda --example forty_five_worker resident_restart
cargo build --manifest-path ../rust-agent/Cargo.toml --release --locked --features cuda --example rust_agent
(cd ../rust-agent && python3 -m integrations.rust_agent.qualify target/release/examples/rust_agent)
```

Some older kernel diagnostics require separate PTX fixtures. The comparison
used previously generated references from `2f5a127`. For those tests,
point `TNSR_ONLINE_SCALAR_GOLDENS` at the three online attention modules
and `TNSR_NN_RECTANGULAR_GOLDEN` at the rectangular NN module. The direct
MMA and four-warp tests resolve their reference trees under
`target/paper-kernels` relative to the test process working directory.
