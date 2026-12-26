# Local model qualification

The [model I/O plan](inference-and-model-io.md) separates migration,
inference and GPU qualification. These checks run on Linux x86-64 with
Rust 1.90. The reference runs use local files and a CPU decoder. No model weights are
stored in Git except small test fixtures.

## Reproduce the reference runs

Use a Python 3.11+ environment with NumPy, Jinja2, tokenizers, safetensors,
OpenAI and llama.cpp's `gguf` package (0.19.0 for the quantizer comparison).
The explicit [fetch script](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/inference/fetch.py) pins file
hashes and repository revisions. Pass `--offline` to verify an existing
directory. The Rust loader and server never fetch files. Use fresh output
paths for exports. The following commands run from the workspace root.

```sh
cargo build --release --locked -p tnsr-hf -p tnsr-serve
hf=target/release/tnsr-hf
checks=../tnsr-research/integrations/inference
python "$checks/fetch.py" smol target/smol
python "$checks/fetch.py" qwen target/qwen
"$hf" inspect target/smol
"$hf" inspect target/qwen/qwen.gguf
"$hf" generate target/smol 'The capital of France is' --logits target/smol.logits >target/smol.out
python "$checks/check_smollm.py" target/smol target/smol.out target/smol.logits
"$hf" generate target/qwen/qwen.gguf 'What is 2+2? Reply with one digit.' --tokens 2 --logits target/qwen.logits >target/qwen.out
python "$checks/check_gguf.py" llama-completion target/qwen/qwen.gguf target/qwen.out
head -c 8388608 target/qwen/qwen.gguf >target/qwen/qwen.header
TNSR_QWEN_REFERENCE="$PWD/target/qwen" cargo test --locked -p tnsr-hf --lib qwen:: -- --include-ignored
```

- **SmolLM2-135M-Instruct** at `12fd25f77366fa6b3b4b768ec3050bf629380bac`
  loaded 272 BF16 tensors from one HF Safetensors file. The NumPy
  full-prefix reference matched the rendered prompt, all 35 input IDs,
  seven greedy text tokens and EOS. Maximum absolute difference across
  the last prompt logits was 0.00005927. The reply was “The capital of
  France is Paris.”
- **Qwen2.5-Coder-7B-Instruct Q4_K_M** at
  `13fb94bfda8c8cf22497dc57b78f391a9acb426a` contained 141 F32, 169 Q4_K
  and 29 Q6_K tensors in 4,683,073,536 bytes. The tokenizer has 151,665
  usable IDs. The model has 399 additional padded rows. The adapter uses
  QKV biases, an untied output and half-split rotary dimensions. The
  [llama.cpp implementation](https://github.com/ggml-org/llama.cpp/blob/47bde17ba/src/llama-model.cpp)
  describes the rotary selection. Build 13693 of llama-completion and tnsr
  matched on 41 prompt IDs and the answer `4`. This short check tests prompt
  alignment and greedy output only. The CPU scalar and optimized tnsr
  runs produced byte-identical serialized first-step logits over all 152,064
  rows. In one cold run each, prefill took 221.5 s and 8.1 s respectively.
  Host contention varied. Use the repeated measurements below for timing.

## Model-only exports

```sh
"$hf" export-hf NATIVE_CHECKPOINT TOKENIZER_DIRECTORY target/hf-export
"$hf" generate target/hf-export --raw 'fn main() {' --tokens 3
python "$checks/check_exports.py" hf NATIVE_CHECKPOINT TOKENIZER_DIRECTORY target/hf-export
"$hf" export-gguf target/smol target/smol/dense.gguf
"$hf" export-gguf target/smol target/smol/q8.gguf --q8
python "$checks/check_exports.py" gguf target/smol target/smol/dense.gguf target/smol/q8.gguf
"$hf" generate target/smol/q8.gguf 'The capital of France is' --logits target/q8.logits >target/q8.out
python "$checks/check_smollm.py" target/smol target/q8.out target/q8.logits target/smol/q8.gguf
```

HF export handles tied, global, non-recurring native rotary models and
checks the original tokenizer digest. A v1 Rust byte BPE becomes a fast
HF tokenizer with explicit control IDs. Use `--raw` for plain text. No chat
template is invented. One converted 126M model matched all 125,854,464
FP32 values in 146 HF tensors and all 16,384 vocabulary entries and merge
ranks in the independent Python reader.

The GGUF exporter supports Llama layouts and requires the corresponding
`tokenizer.json` and `tokenizer_config.json` beside the output for generation.
It checks the tokenizer digest on load. SmolLM2's dense export matched all
272 tensors after BF16 promotion and rotary row mapping. All 211 Q8_0
matrices matched the independent quantizer byte for byte. The 61 vectors
retained FP32. Across quantized values the weight RMSE was 0.001045 and
maximum absolute error was 0.03564. On identical quantized bytes the
independent decoder's last-position logits differed by at most 0.00006869.
The greedy continuation stayed unchanged on this prompt.
The [FP32 and Q8_0 comparison](quantization-comparison.md) adds export
costs, physical storage, process memory, latency and 12 labeled prompts.

## Loopback and performance

```sh
python "$checks/check_client.py" target/release/tnsr-serve target/smol
python "$checks/check_tools.py" target/release/tnsr-serve target/qwen/qwen.gguf
python "$checks/bench_chat.py" target/release/tnsr-serve target/smol
```

The [local server](../crates/tnsr-serve/README.md) passed the OpenAI SDK
chat and streaming checks with identical usage (35 input and 8 output
tokens). The Qwen tool test explicitly requested XML framing. It returned
a validated `weather` call for Paris (172 input and 23 output tokens).
The SDK client supplied a fixed 17°C value and the model streamed the
answer back (213 input and 12 output tokens). Tool selection is probabilistic
with ordinary prompts. Initial trials produced malformed or differently
tagged text. Only a complete framed call passing schema checks can become a
tool call. The client must check the finish reason before acting.

The CPU server uses one generation slot. The SDK benchmark used an
eight-entry waiting queue, 39–40 input tokens and an eight-token greedy
budget per request. It warmed up once at each concurrency and then timed
three batches. Each request began with a distinct numbered user message.
The common system prefix can be reused within the trusted session. Times
include queueing, with nearest-rank p50 and p95. All 39 requests succeeded.

| Clients | Samples | First text p50 / p95 (ms) | Total p50 / p95 (s) | Aggregate tokens/s | Median tokens/s per request |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 120 / 123 | 0.38 / 0.38 | 20.83 | 20.84 |
| 4 | 12 | 535 / 1,311 | 0.81 / 1.58 | 20.42 | 6.96 |
| 8 | 24 | 1,277 / 2,627 | 1.54 / 2.87 | 21.84 | 4.54 |

See the [prefill and projection measurements](../crates/tnsr-inference/benches/README.md)
for the 512, 8,192 and shared 12,000 + 1,000 token traces. The
[page scheduler](../crates/tnsr-inference/src/scheduler.rs) is a CPU
ownership and fairness reference. The server still uses a per-session
KV cache and a bounded queue. See the [Qwen timing study](qwen-throughput.md)
for repeated CUDA and llama.cpp single-request measurements. Device sampling,
paged CUDA execution and comparisons with SGLang, vLLM and the rollout
worker remain open.

## Packed Qwen on CUDA

The CUDA path is opt-in for the Qwen2.5-Coder-7B-Instruct Q4_K_M GGUF
above. The CPU remains the default. An unsupported layout, invalid context
or insufficient free memory fails the CUDA request. No CPU fallback runs.
The host model retains its packed backing bytes. Each device matrix is
uploaded once in its original Q4_K or Q6_K layout. Generated Tile IR
kernels unpack blocks inside embedding lookups and dot products. Norms,
biases, activations and KV are FP32.

Each session uses one stream, one contiguous KV cache and a scratch area
for up to 32 consecutive prompt tokens. Attention is causal within a chunk.
Only the final position goes through the untied vocabulary head. The host
receives one full logits row per call and performs sampling. The server
uses the same single generation slot and prefix isolation rules as on CPU.

### Device-free checks

Run from the workspace root. Set `TNSR_PTXAS` to an NVIDIA assembler
executable to also assemble every kernel for SM 8.9. Without that variable
the test stops after PTX generation and inspection.

```sh
export TNSR_QWEN_GGUF="$PWD/target/qwen/qwen.gguf"
cargo build --release --locked --features cuda -p tnsr-hf -p tnsr-serve
target/release/tnsr-hf cuda-plan "$TNSR_QWEN_GGUF" --context 8192
cargo test --locked -p tnsr-cuda-kernels --lib linear::packed
cargo test --locked -p tnsr-cuda --features cuda --lib rotary::quantized
```

The pinned model passed payload validation. All 54 kernel variants
assembled with ptxas 12.9, including 40 for the default path and 14 for
[experimental BF16 prefill](qwen-throughput.md#experimental-bf16-prefill).
The device results below apply to the original FP32 configuration. At 8,192 tokens the plan reports the following
allocation sizes. The KV cache grows by 112 KiB per token.

| Device payload | Bytes |
| --- | ---: |
| Packed matrices and FP32 vectors | 4,677,120,000 |
| Keys and values | 939,524,096 |
| Scratch, rotary table, metadata and logits | 14,960,900 |
| Total | 5,631,604,996 |

Admission checks free memory against the total plus `--reserve-mib`
(default 1,024 MiB) before allocating model buffers. The reserve provides
headroom for the driver, modules, allocation rounding and other workloads.
On the RTX 4080, the highest sampled process memory was 5,712 MiB with
the default context. Sampling used `nvidia-smi` at roughly 200 ms intervals
and may miss short peaks. A raw prompt containing 8,191 repetitions of
` x` occupied 8,191 token positions and returned one token. Prefill took
117.004 s, about 70 tokens/s. This checks capacity and finite output.
The CPU comparison below used a shorter prompt.

### Device checks

The packed Qwen kernels use the CUDA driver directly. The separate dense
rotary decoder tested by the full CUDA workspace suite also needs a
CUDA 12.9 compatible cuBLAS library on the dynamic loader's search path.

Once the GPU is idle, run these in order with the same exported model path.
The kernel tests compare packed dot products with CPU decoding and
partitioned attention with an unsplit scan. Model tests compare all
152,064 scores after prefill, incremental decode, a rewind, a changed
suffix and a reset. They also compare one uninterrupted prefill of 520
tokens with nine single-token steps after a 511-token prefix.
The CLI comparison requires identical greedy tokens and a maximum absolute
logit error of 0.01. The final test checks a real SDK tool call followed by
a streamed reply.

```sh
cargo test --locked -p tnsr-cuda --features cuda --lib rotary::quantized -- --ignored --test-threads=1
cargo test --release --locked -p tnsr-hf --features cuda --lib qwen_cuda -- --ignored --test-threads=1
python ../tnsr-research/integrations/inference/check_cuda.py target/release/tnsr-hf "$TNSR_QWEN_GGUF"
python ../tnsr-research/integrations/inference/check_tools.py target/release/tnsr-serve "$TNSR_QWEN_GGUF" --cuda
```

The original qualification used the 16 GiB RTX 4080 with the pinned GGUF. The
projection test matched the CPU GGUF decoder exactly. In the CLI check,
all eight greedy tokens matched. Across 152,064 logits after the 37-token
prompt, maximum absolute error was 0.0000345 and mean absolute error was
0.00000407. The CUDA server returned the requested weather call for Paris
and streamed the answer with the client's 17°C value. Usage matched the
CPU tool run above.

In that single CLI run, CUDA prefill took 392 ms and the seven additional
decode steps took 554 ms. Loading the model and initializing the device
took 11.67 s. Host compilation was running concurrently, so these are
smoke-test timings. Use an idle host and repeated trials for comparisons.

For an interactive smoke test, run either command below.

```sh
target/release/tnsr-hf generate "$TNSR_QWEN_GGUF" 'What is 2+2? Reply with one digit.' --cuda --tokens 2
target/release/tnsr-serve --model "$TNSR_QWEN_GGUF" --id coder --cuda --context 8192 --reserve-mib 1024
```
