# Qwen single-request CUDA throughput

This covers the first scenario in the [performance plan](inference-and-model-io.md#benchmark-and-handoff).
One request runs at a time on a 16 GiB RTX 4080 with driver 595.112.07
and a Ryzen 7 3700X. The model is Qwen2.5-Coder-7B-Instruct Q4_K_M.
The [fixture manifest](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/inference/fetch.py) pins both the
GGUF and tokenizer by commit and SHA-256.

## Results

At 8,192 prompt tokens, median tnsr decode throughput rose **4.54×**
and time to first token fell from **117.2 s to 75.1 s**. At 512 tokens,
decode throughput rose **30%** and time to first token fell from 5.47 s
to 3.40 s. The largest remaining cost is prompt processing.

All 24 timed requests in the table succeeded. Each run produced the
same 16 greedy token IDs as its tnsr baseline, including llama.cpp.
For each prompt, the optimized tnsr first-step FP32 logits matched the
baseline byte for byte across all three runs. This check covers the
prefill path. All three prompt lengths end on full chunk boundaries.
For decode, the cache comparison below uses a numerical tolerance.
The prompts share a suffix and elicited the same completion, so
these traces provide limited evidence about generation quality.

An initial llama.cpp launch stopped before warmup because the default
logging level omitted GPU placement. The reported runs used verbosity
level 4 and verified all layers on CUDA before sending requests.

The [individual trials](benchmarks/qwen) include each model and trace
digest, output IDs, and tnsr first-step logits digest. Each pair below
gives median / nearest-rank p95. With three trials, p95 is the maximum
observation, so these runs cannot characterize production tail latency.
The load column is a single observation in milliseconds.

| Prompt | Engine | Load ms | TTFT ms | Prefill tok/s | Decode tok/s | Total ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | tnsr before | 6,831 | 334.36 / 334.40 | 95.74 / 95.85 | 56.50 / 56.58 | 599.51 / 599.85 |
| 32 | tnsr after | 6,545 | 208.13 / 208.56 | 153.84 / 154.04 | 56.16 / 56.34 | 475.65 / 475.70 |
| 512 | tnsr before | 7,548 | 5,474.09 / 5,475.14 | 93.53 / 93.64 | 42.24 / 42.29 | 5,829.17 / 5,829.85 |
| 512 | tnsr after | 6,895 | 3,400.22 / 3,400.51 | 150.59 / 150.61 | 55.08 / 55.54 | 3,672.83 / 3,673.73 |
| 512 | llama.cpp | 1,912 | 62.16 / 62.24 | 8,365.74 / 8,570.33 | 123.43 / 125.30 | 182.77 / 184.16 |
| 8,192 | tnsr before | 7,703 | 117,168.03 / 117,176.43 | 69.92 / 69.95 | 8.39 / 8.39 | 118,955.07 / 118,964.19 |
| 8,192 | tnsr after | 7,035 | 75,081.44 / 75,083.05 | 109.11 / 109.11 | 38.06 / 38.09 | 75,475.57 / 75,478.91 |
| 8,192 | llama.cpp | 1,859 | 1,040.80 / 1,042.25 | 7,897.52 / 7,905.26 | 114.06 / 114.89 | 1,174.07 / 1,185.25 |

The 32-token control uses the final 32 IDs of the 512-token input.
This keeps decode below the split threshold. An intermediate build carrying
extra multiply-by-one and add-zero index expressions in the single-token
kernel fell to 42.9 decode tokens/s on that control. Keeping the original
address expressions restored 56.2 tokens/s against 56.5 at baseline.
The control matters because the faster attention scan at 512 tokens hid
the regression in the projection kernel.

## Where time still goes

Prefill dominates the 16-token request. Even on the 512-token trace,
llama.cpp processes the prompt about 56 times faster on the same file.
For the next optimization, profile packed projections separately from
attention inside prefill. Compare tiled matrix multiplication with the
current eight-token dot products. Include unpacking and any data conversion
in timing and repeat the output checks before choosing a lower precision.
The results here do not isolate the cost of any particular dtype.

Shared-prefix scheduling, concurrent independent requests and rollout
performance remain separate scenarios in the plan.

## How to reproduce

Use a release build with Rust 1.90, Python 3.11+ and tokenizers 0.22.2.
The reference uses the Linux x64 CUDA 12.8 server and matching runtime
from [llama.cpp b13693](https://github.com/ggml-org/llama.cpp/releases/tag/b13693).
Set `LLAMA_BIN` to the directory containing the extracted binaries and
shared libraries. Run from the repository root with the GPU available.
The baseline commit adds only the benchmark harness to `0295671`.
The optimized kernels are in `f476581`. Use the current scripts for both
builds to include the 32-token control and GPU offload diagnostics.

```sh
set -eu
checks=../tnsr-research/integrations/inference
d="$PWD/target/throughput"
model="$PWD/target/qwen/qwen.gguf"
python "$checks/fetch.py" qwen target/qwen
python "$checks/trace_qwen.py" target/qwen/tokenizer.json "$d"
git worktree add --detach "$d/before" f3f5767
for name in baseline optimized; do
    src="$PWD"
    if [ "$name" = baseline ]; then src="$d/before"; fi
    cargo build --locked --release --manifest-path "$src/Cargo.toml" \
        --target-dir "$d/build-$name" -p tnsr-hf --features cuda --example bench_qwen
    for n in 32 512 8192; do
        "$d/build-$name/release/examples/bench_qwen" "$model" "$d/$n.json" >"$d/$name-$n.jsonl"
    done
done
python "$checks/summarize_qwen.py" "$d/baseline-32.jsonl" "$d/optimized-32.jsonl"
for n in 512 8192; do
    LD_LIBRARY_PATH="$LLAMA_BIN:${LD_LIBRARY_PATH:-}" python "$checks/bench_llama.py" \
        "$LLAMA_BIN/llama-server" "$model" "$d/$n.json" >"$d/llama-$n.jsonl"
    python "$checks/summarize_qwen.py" "$d/baseline-$n.jsonl" \
        "$d/optimized-$n.jsonl" "$d/llama-$n.jsonl"
done
```

Each process loads the model once, warms up with up to 512 input and 16
output tokens, then runs three measured trials with the KV cache reset.
Both engines receive identical raw token IDs for synthetic Rust code
ending in a request to sum a slice. No chat template or tokenization runs
inside the timer. The requested context is 8,256 tokens.
llama.cpp rounded its slot capacity up to 8,448. The harness verified
all 29 layers were offloaded for each reference run. Greedy selection
runs for 16 tokens with EOS suppressed. The first token comes from
prefill, leaving 15 decode steps. There is no batching or speculation.

The [tnsr example](../crates/tnsr-hf/examples/bench_qwen.rs) times through
the synchronized logits copy. Decode includes CPU selection. The
[llama.cpp runner](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/inference/bench_llama.py) checks full
GPU offload and uncached prompt counts and uses server stage timers for
throughput. Time to first token (TTFT) and total latency use the caller's
clock, in process for tnsr and over loopback HTTP with streaming for
llama.cpp. Load is one observation per process, including tnsr model
validation and upload or llama-server startup through readiness. The
filesystem cache was uncontrolled. Some builds and CPU checks overlapped
the measurements. These numbers characterize this host and trace only.

## What changed

- During prefill, one warp decodes each Q4_K or Q6_K block once for up
  to eight independent dot products. Reduction order within each dot stays
  fixed. Only scratch rows may be padded. Small requests and buffers
  that cannot hold a padded tile retain the single-token kernel.
- Starting at 512 live keys, single-token attention divides each query
  head across 16 contiguous KV ranges. A generated merge weights each
  local result by its softmax normalizer. Both temporary arrays reuse
  existing scratch after rotary embedding. The different reduction order
  can change low bits in decode.
- For the 128-element attention head, the generated score loop loads
  eight query and key pairs per iteration in the original sum order.
- The model, FP32 activations, accumulation and KV storage are unchanged.
  The [memory plan](local-model-qualification.md#device-free-checks) still
  applies. The changes use generated Tile IR and PTX.

## Correctness checks

The [device checks](local-model-qualification.md#device-checks) cover
both sides of the 512-key boundary. The packed projection test matched
the independently decoded fixture exactly, including nonmultiples of
eight and an undersized scratch buffer that requires the fallback.
Partitioned attention agreed with the full scan to within 0.00001 at
511, 512, 513, 8,192 and 8,193 keys. On the actual Qwen weights, a
511-token prefill plus nine individual steps matched one 520-token
prefill within 0.01 for every one of the 152,064 final logits and
selected the same top token. The shorter CPU versus CUDA cache test
also passed, including rewinds and resets.

## Experimental BF16 prefill

The timings above predate this experiment. FP32 remains the default.
On SM 8.0 or newer, `PackedPrefill::Bf16` enables tensor cores for packed
Q4_K and Q6_K layer projections on complete 32-token chunks. Each block
produces a 32 × 32 output tile, unpacking weights and rounding both operands
to BF16 in shared memory. Accumulation, bias, residuals and KV storage stay
in FP32. Short chunks, decode and the final vocabulary projection retain
FP32 dots. Changing prompt chunk boundaries can therefore change logits.

A CPU test interprets the optimized staging loops and checks the result
against independently decoded, BF16-rounded weights and inputs. For SM 8.9,
ptxas 12.9 reported 56 registers per thread, 36 KiB of shared memory per
block and no spills for each of the 14 new variants. The rounded
projection test passed on the RTX 4080.

The [paired runs](benchmarks/qwen/prefill) used the same pinned GGUF
and traces as above. Every FP32 run reproduced the archived first-step
logit hash. BF16 reproduced all 16 greedy tokens in every run. The
logits changed as expected. Drift below compares the first measured
prompt's final logits over 151,665 unpadded vocabulary entries.

| Prompt tokens | Trials per mode | FP32 prompt tok/s | BF16 prompt tok/s | Speedup | Max abs | RMSE | KL (nats) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3 | 153.7 | 463.7 | 3.02× | 0.04033 | 0.00636 | 5.82e-07 |
| 512 | 3 | 150.6 | 438.5 | 2.91× | 0.02846 | 0.00576 | 6.55e-08 |
| 8,192 | 1 | 109.2 | 208.3 | 1.91× | 0.03979 | 0.00623 | 4.49e-08 |

The shorter traces report medians. At 512 tokens median time to first
token fell from 3.40 s to 1.17 s and decode stayed near 56 tokens/s.
The 8,192-token pair is a single long-context check. Each pair ran FP32
first, so GPU clocks and trial order can affect these timings. The three
prompts share a suffix and do not measure general generation quality.

To reproduce, run the [device checks](local-model-qualification.md#device-checks)
including the rounded projection test. Then use the same pinned
`TNSR_QWEN_GGUF` and adjacent tokenizer from the workspace root.
The commands below use three trials at every length to match the
archived trial counts. For the single 8,192-token check above, both
modes used `--trials 1` and we compared hashes and token IDs directly
with the first archived trial.

```sh
cargo build --release --locked -p tnsr-hf --features cuda --example bench_qwen
d=$(mktemp -d "$PWD/target/qwen-prefill.XXXXXX")
python3 ../tnsr-research/integrations/inference/trace_qwen.py "$(dirname "$TNSR_QWEN_GGUF")/tokenizer.json" "$d"
bench=target/release/examples/bench_qwen
for n in 32 512 8192; do
    "$bench" "$TNSR_QWEN_GGUF" "$d/$n.json" \
        --logits "$d/f32-$n.f32" >"$d/f32-$n.jsonl"
    "$bench" "$TNSR_QWEN_GGUF" "$d/$n.json" --bf16-prefill \
        --logits "$d/bf16-$n.f32" >"$d/bf16-$n.jsonl"
    python3 ../tnsr-research/integrations/inference/summarize_qwen.py \
        "docs/benchmarks/qwen/optimized-$n.jsonl" "$d/f32-$n.jsonl"
    python3 ../tnsr-research/integrations/inference/summarize_qwen.py \
        "$d/f32-$n.jsonl" "$d/bf16-$n.jsonl" \
        --logits "$d/f32-$n.f32" "$d/bf16-$n.f32"
done
```

First check FP32 against the archived results. The Tile IR address cost
change affects generated Q6_K code, so check token and logit hashes as
well as timings. Then compare FP32 and BF16 medians and greedy outputs.
The optional dumps capture the first measured prompt's final logits outside
the timer. The summary verifies their hashes and reports maximum absolute
error, RMSE and KL divergence from FP32 to BF16 over the unpadded vocabulary.
Repeat with the run order reversed to check sensitivity to GPU clocks.
