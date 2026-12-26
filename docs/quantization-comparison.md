# CPU comparison of FP32 and Q8_0 weights

On SmolLM2-135M-Instruct, Q8_0 reduced median time for a fresh CLI chat
request from **1,458 ms to 733 ms** and peak resident memory by **69%**.
Both formats produced the same answer. They also chose the same next token
on 12 short prompts, with one later divergence. This is one weight-only
inference workload for [issue #19](https://github.com/tninesling/tnsr/issues/19).

## Reproduce

Use a Linux host with GNU time at `/usr/bin/time`, a release build of
`tnsr-hf` and the Python environment from [local model qualification](local-model-qualification.md).
The recorded run used Python 3.14, NumPy 2.5.5, tokenizers 0.22.2, Jinja2
3.1.6, safetensors 0.8.0 and llama.cpp's gguf 0.19.0. Start in the workspace
root with the local SmolLM2 fixture pinned by [fetch.py](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/inference/fetch.py)
at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`.

```sh
cargo build --locked --release -p tnsr-hf
OPENBLAS_NUM_THREADS=1 python ../tnsr-research/integrations/inference/bench_q8.py \
    target/release/tnsr-hf target/smol --scratch target
```

The [benchmark](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/inference/bench_q8.py) verifies the four
input files offline, writes its own exports and tokenizer sidecars in a
temporary directory and prints [JSON](benchmarks/smollm-q8.json) with all samples, hashes, token IDs,
reference checks and per-prompt results. Allow about 1.3 GB of scratch
space and several GB of free RAM. Existing exports are never reused.
Keep the CPU and storage free of competing work for comparable timings.

## Weights and physical storage

Both exports start from the same 269,060,552-byte BF16 Safetensors file.
The exporter promotes values to FP32 and reorders the rotary query and
key rows for GGUF. The dense baseline stores these FP32 values. The
[Q8_0 writer](../crates/tnsr-io/src/gguf/blocks.rs) groups each eligible
matrix row into consecutive blocks of 32. Each block stores one little-endian
FP16 scale followed by 32 signed bytes. The scale is the maximum absolute
value divided by 127. Codes use the FP32 reciprocal before scale storage
and round ties away from zero. Zero blocks have zero scale and codes.
On CPU, a decoded row multiplies each signed code by the stored scale in
FP32. Activations, dot-product accumulation and the KV cache stay FP32.
Both formats use the same [row-based projection](../crates/tnsr-inference/src/matrix.rs)
and share the embedding with the output head.

| Bytes unless indicated | FP32 GGUF | Q8_0 GGUF |
| --- | ---: | ---: |
| Matrix values, 211 tensors | 537,919,488 | 134,479,872 |
| 4,202,496 FP16 scales in the packed model | 0 | 8,404,992 |
| 61 FP32 vectors | 140,544 | 140,544 |
| Total tensor payload | 538,060,032 | 143,025,408 |
| Header and padding | 17,152 | 17,216 |
| File length | 538,077,184 | 143,042,624 |
| Filesystem blocks allocated, in bytes | 538,083,328 | 143,044,608 |

The independent GGUF reader reports tensor sizes. The script checks
these against the encoding widths and records file length and Linux
`st_blocks × 512`. Allocated bytes vary by filesystem. Each format also
requires the same 2,108,320 bytes of tokenizer sidecars. All repeated
exports matched their format's SHA-256 digest.

- FP32 `31f37dc1b6fb07f35f6c2aad688cbec8bf91dacff5bf78a15367a417e909cd4f`
- Q8_0 `3a6a4b6c667f9570d706a2a59d6d8b609dd170beb6cadd2733f4e5063ed02688`

## Conversion and end-to-end latency

The host ran Linux x86-64 on an AMD Ryzen 7 3700X with Rust 1.90.0 and
native CPU code generation. Projections share a pool of up to eight
workers. The copied release binary included CUDA support, and the
benchmark verified CPU selection. An unrelated GPU workload was active
on the host. Timings are indicative and include possible host contention.

For each phase, warm up each format once and alternate the order of the
two formats on successive pairs. Use three measured exports and five
measured generations per format. Every invocation starts a new process
with a warm filesystem cache. Elapsed time wraps the complete GNU time
command and child process, including startup, output and exit. Peak RSS
uses GNU time's `%M` for the child, taking the maximum across measured
runs. Export includes loading, promotion, packing where applicable,
archive validation, writing and syncing a new file. Hash comparisons and
independent quality checks run outside the timer.

| Metric | FP32 | Q8_0 |
| --- | ---: | ---: |
| Export median, ms (range) | 1,892 (1,857–2,113) | 1,267 (1,223–1,332) |
| Export peak RSS, KiB | 1,864,216 | 1,093,004 |
| Full generation median, ms (range) | 1,458 (1,450–1,518) | 733 (729–760) |
| Generation peak RSS, KiB | 557,964 | 172,408 |
| Load, render and tokenize median, ms | 620 | 223 |
| Prefill median, ms | 169 | 139 |
| Greedy decode median, ms | 607 | 346 |

The timed chat prompt was “The capital of France is” with the original
template. All invocations used 35 input tokens and an eight-token budget,
producing seven text tokens and EOS. The answer was “The capital of France
is Paris.” The initial logits come from prefill. Decode includes seven
subsequent model steps and greedy selection. The CLI emits integer stage
times, each summarized separately. The **1.99×** end-to-end speedup
includes a substantial loading benefit. Export times measure total
conversion cost and cannot isolate the quantization arithmetic from the
smaller write and validation costs.

## Output checks

[check_exports.py](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/inference/check_exports.py) verified
all 272 dense tensors bit for bit against the promoted source and all 211
packed matrices against the independent gguf quantizer. Weight RMSE over
the quantized elements was 0.001045 and maximum absolute error was 0.035645.
[check_smollm.py](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/inference/check_smollm.py) replayed the
timed chat in NumPy using the original BF16 values for FP32 and independently
dequantized GGUF bytes for Q8_0. Both runs reproduced the prompt and greedy
token IDs through EOS. Maximum absolute logit error against the respective
reference was 0.00004783 and 0.00007669 at the last prompt position.

For a separate comparison between formats, the harness uses 12 fixed
raw prefixes spanning facts, arithmetic, sequences and Python. Each
has a specified one-token completion. It checks identical input IDs,
scores the label under the full 49,152-token softmax and compares up to
four greedy tokens per prefix.

| Fixed-prefix measure | FP32 | Q8_0 |
| --- | ---: | ---: |
| Exact next-token label matches | 8/12 | 8/12 |
| Mean label negative log likelihood, nats | 1.34677 | 1.34765 |

The first choices agreed on 12/12 prompts and greedy sequences on 11/12.
After “The largest planet in our solar system is”, the outputs began
“ Jupiter, which is” and “ Jupiter, with a”. Across 589,824 last-position
logits, FP32 versus Q8_0 RMSE was 0.19430 and the largest absolute shift
was 0.86087. Mean KL divergence from FP32 to Q8_0 was 0.001528 nats.

These hand-written probes measure local sensitivity. Exact labels penalize
alternative wording and formatting, and both models made errors. The sample
cannot establish general accuracy, long-context behavior, sustained serving
throughput or performance on other models and hardware.
