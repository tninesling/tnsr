# Long-context device comparison

Run these commands from the workspace root. Printing a plan, saving a plan and running the unit tests all work on a CPU host with the Python standard library. A saved plan uses a new directory.

```sh
python3 -m integrations.rust_agent.long_context.bench
python3 -m integrations.rust_agent.long_context.bench --output /tmp/context-plan
python3 -m unittest integrations.rust_agent.long_context.bench.test_bench
```

## When the training GPU is free

Build the probe from the same checkout that contains the oracle. The execution command needs the CUDA toolchain, cached Cargo dependencies and `nvidia-smi`. It targets physical GPU 0 and pins both CUDA workloads to its UUID. Choose a new results directory.

```sh
cargo build --locked --offline --release --features cuda --example rotary_decoder_probe
python3 -m integrations.rust_agent.long_context.bench --execute-gpu \
    --output "$HOME/Documents/tnsr/long-context-device-$(date +%Y%m%d-%H%M%S)"
```

The runner builds a fresh or cached CUDA library test executable with Cargo, then requires exactly the windowed attention oracle to pass. It sets `TNSR_REQUIRE_CUDA=1` so unavailable hardware fails the test. It checks for other compute processes, at least 12 GiB free and utilization below 20% before starting the oracle and each device probe. It aborts on a failed probe, missing telemetry, missing fused pairs, another compute process, sampled free memory below 1 GiB, or numerical disagreement. The sampler can miss short spikes. These thresholds cannot guarantee that the driver can satisfy every allocation.

## Reading the results

At 1,024, 2,048, 4,096 and 8,192 tokens, the harness starts a fresh probe for each of four variants. Each runs twelve synthetic updates with identical seed, model and input. A separate host planning pass checks the expected 12 attention and 12 SwiGLU pairs, with nine local layers in hybrid mode.

| Variant | Attention | FFN checkpointing | Paired control |
| --- | --- | --- | --- |
| dense | Full causal, streaming | Off | |
| replay | Full causal, streaming | On | dense |
| hybrid | Window 512, full every fourth layer | Off | |
| both | Window 512, full every fourth layer | On | hybrid |

- `plan.json` records the exact matrix and oracle commands. A plan alone contains no measurements.
- `results.jsonl` starts with the oracle, device metadata and executable digests. A complete run has 17 successful records. Any failed record ends the run. Review the corresponding raw log and rerun in a fresh directory.
- `*.plan.log` records pattern checks. `*.log` records probe output. The median uses per-update sequence length divided by measured update seconds, excluding updates one and two. Wall time includes startup, graph construction, compilation, all updates and sampling overhead.
- `*.samples.jsonl` records device memory and utilization at approximately 100 ms intervals plus query time. The device peak includes desktop and driver memory while the probe PID was observed. Pool high-water values come directly from the probe. Treat either peak as an estimate for real training with validation and accumulation.
- Parity compares every loss and gradient norm, including warmups, at the printed precision of five and four decimal places respectively. Positive saved MiB indicates lower peak usage. A throughput ratio above one indicates a faster checkpointed arm. Hybrid and full causal losses can diverge by design.

These synthetic updates do not access training data or write checkpoints. Use separate matched training arms to evaluate the quality of Rust completions.
