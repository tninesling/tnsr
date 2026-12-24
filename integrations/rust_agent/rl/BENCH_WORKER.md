# Profiling GRPO updates

Replay the same ordered batches in two modes. The fresh mode starts one process per batch and restores Adam from each previous checkpoint. The worker mode sends all requests to one process. Both write a complete model, optimizer and state for every update. This measures optimizer throughput on fixed inputs. Keep the resulting checkpoints separate from training and evaluation.

## Inputs

Build the integrated trainer with `cargo build --release --features cuda --example rust_agent`. Select a starting supervised or persistent CUDA GRPO checkpoint, its tokenizer and at least two saved `groups.jsonl` batches with mixed rewards. Use the eligible batches immediately following that checkpoint in their original order. Use the same hyperparameters as the original optimizer. Matching padded widths exercise graph reuse. A separate test across a width change checks graph rebuilding.

Preview from the repository root with these environment variables pointing to existing inputs and a fresh scratch directory.

```bash
python3 -m integrations.rust_agent.rl.bench_worker \
  target/release/examples/rust_agent "$PARENT" "$TOKENIZER" "$SCRATCH" \
  "$BATCH1" "$BATCH2" --lr 1e-6 --clip .2 --beta .01 --epochs 1
```

The preview hashes the inputs and prints the plan. To run, hold the shared GPU reservation for the whole command and append `--cuda`. Reserve space for two full checkpoints per batch, approximately six times the FP32 model size per batch. The launcher reads the source checkpoint, tokenizer and trajectories in place. All outputs go under the new scratch directory. Repeat with a fresh directory and `--worker-first` to check filesystem and compiler cache effects.

## Reading the results

- `result.json` appears only after both modes complete and pass comparison. The default requires identical SHA-256 hashes for all corresponding state, model and Adam files. The benchmark checks parent hashes, optimizer steps, trajectory hashes, tokenizer, durability markers and worker acknowledgments.
- `comparison.json` records the raw FP32 word mismatch counts and maximum absolute errors per tensor for changed payloads, including on failure. Set `--atol` explicitly to allow a finite absolute difference up to 0.000001. This applies only to weights and optimizer moments. The comparison still requires identical manifests, matching metadata and valid parent hashes for each trajectory. A nonzero tolerance never relabels different checkpoints as identical. NumPy accelerates the FP32 comparison when installed.
- `process_seconds` includes subprocess startup, all requests, checkpoint publication and teardown. Input validation and the benchmark's independent file hashing are outside this timer. `speedup` is fresh process time divided by worker process time.
- `warm_seconds` sums the internal timings for requests after the first. `warm_speedup` compares those sums. Startup, shutdown, rollout generation, Rust verification, queueing and any gap between requests are outside these intervals.
- The benchmark enables `TNSR_GRPO_PROFILE=1`. The trainer writes one `grpo_profile` JSON object to stderr per published request. The phase counters accumulate across epochs. CUDA phase boundaries synchronize the resident stream when profiling. Accumulation includes the forward and backward passes, gradient accumulation and loss readback. Step timing includes clipping and Adam. Snapshot and publication include the cost of preserving a resumable state. These are host wall times. Use the profiler for device kernel durations.

## Recheck a saved comparison

The following reads a saved comparison directory, including the output of a failed byte-exact comparison. It rehashes each checkpoint and validates the recorded timings and lineage without launching a process or modifying files. Choose a tolerance consistent with the experiment and report any difference.

```python
from integrations.rust_agent.rl.bench_worker import recheck

report = recheck(scratch, atol=1e-8)
print(report["accepted"], report["identical_checkpoints"])
for step in report["comparisons"]:
    print(step["step"], step["model"]["max_abs"], step["optimizer"]["max_abs"])
```

## Optional CUDA trace

With NVIDIA Nsight Systems available on PATH, use a separate scratch directory and add `--cuda --nsys`. Only the worker runs under Nsight. The launcher checks equality again and omits speedup claims because tracing affects the timing. For example, inspect the captured CUDA graph nodes, memory copies and host API calls with

```bash
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum \
  "$SCRATCH/worker/trace.nsys-rep"
```

For CPU-only protocol checks run `python3 -m unittest integrations.rust_agent.rl.test_bench_worker` and `cargo test --example rust_agent grpo::profile`.
