# CPU prefill comparison

Run the synthetic benchmark from the workspace root.

```sh
for n in 512 8192 13000
do
    PROMPT_LEN=$n cargo bench --locked -p tnsr-inference --bench prefill
done
```

The fixture is a single FP32 rotary layer with seed 42, width 32, hidden
width 64, vocabulary 256, four query heads and two KV heads. It uses
global attention. Its first 75% of tokens repeat IDs 0 through 255, except
at length 13,000 where the shared prefix is exactly 12,000 tokens. The
remaining tokens repeat the request index. Each mode starts with an
untimed warmup at index zero and runs six sequential requests indexed
one through six. Each request appends token 7 after prefill. The harness
checks exact agreement of both logits rows against full prefill.

Full and chunked modes clear the previous request but retain KV capacity.
Chunked and shared modes process at most 128 positions per layer at once.
Shared mode retains the previous prompt in the same session, including
the warmup prompt. Each new request rewinds past its predecessor's response
and divergent suffix. Calling `Decoder::fork` creates an empty session with
the same immutable weights. It cannot read another session's KV rows.

## Observed results

AMD Ryzen 7 3700X, Linux x86-64, Rust 1.90.0, release profile with native
CPU code generation, default features. Times are nearest-rank percentiles
for six requests per row. The p95 value is the largest sample. All 54
requests passed the logits checks. Other tasks on this host could affect
timings. These numbers describe this small CPU fixture only.

| Prompt | Mode | Reused tokens total | Prefill p50 / p95 (ms) | One-token decode p50 / p95 (µs) |
| ---: | --- | ---: | ---: | ---: |
| 512 | Full | 0 | 6.15 / 6.20 | 24.4 / 26.8 |
| 512 | Chunked | 0 | 5.94 / 5.95 | 24.0 / 25.7 |
| 512 | Shared | 2,304 | 2.50 / 3.31 | 24.0 / 24.9 |
| 8,192 | Full | 0 | 1,452 / 1,828 | 371 / 587 |
| 8,192 | Chunked | 0 | 1,428 / 1,467 | 348 / 824 |
| 8,192 | Shared | 36,864 | 623 / 645 | 350 / 454 |
| 13,000 | Full | 0 | 3,630 / 4,142 | 621 / 1,063 |
| 13,000 | Chunked | 0 | 3,609 / 3,635 | 554 / 559 |
| 13,000 | Shared | 72,000 | 536 / 541 | 556 / 568 |

## Local GGUF projections

The row-backed decoder keeps the original compressed weights. For each
projection and chunk it reads each matrix row once. The CPU packs eight
token positions together for FP32 dot products and assigns output rows to
a shared pool of at most eight workers. Single-token decoding skips the
packing pass. The same fixed order of additions applies in both paths.

Use the SmolLM2-135M-Instruct GGUF exports with their tokenizer sidecars.
Set `TNSR_BENCH_GGUF` to the file under test and run

```sh
cargo test --locked --release -p tnsr-hf --lib packed_projection_timing -- --ignored --nocapture
```

The measurements below used raw IDs 1 through 32 followed by ID 7,
one warmup and three timed requests on the CPU above. Each trial starts
with an empty session on the loaded model. Median times exclude loading
and sampling. Other CPU jobs were running. For each format, the original
serial row loop and the new implementation produced identical SHA-256
digests over all eight FP32 logit rows, including the warmup.

| Format | Serial prefill (ms) | Tiled prefill (ms) | Serial decode (ms) | Parallel decode (ms) |
| --- | ---: | ---: | ---: | ---: |
| Dense FP32 | 2,844.79 | 169.12 | 488.94 | 117.80 |
| Q8_0 | 2,550.88 | 110.57 | 204.98 | 51.88 |

| Format | GGUF SHA-256 | Logits SHA-256 |
| --- | --- | --- |
| Dense FP32 | `31f37dc1b6fb07f35f6c2aad688cbec8bf91dacff5bf78a15367a417e909cd4f` | `699e6d008c5a8fb0580399e38591e696930b873bb97e589917d2a9d3f0ea6801` |
| Q8_0 | `3a6a4b6c667f9570d706a2a59d6d8b609dd170beb6cadd2733f4e5063ed02688` | `76e3df010a1558f8f378a5338551510e5197e3573c6400a13cb2b125f940795e` |
