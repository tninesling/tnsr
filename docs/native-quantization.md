# Post-training quantization of native Rust models

Use `tnsr-hf quantize` on a completed `rust-lm` or `rust-grpo` Safetensors
bundle. **Q8_0 is the default** for these sources. Use Q4_0 when footprint
matters and check quality on the intended workload.
Use FP32 to isolate conversion or runtime
errors. The result is a single CPU inference file with an embedded native
v1 byte-pair tokenizer. Keep the original bundle for training and restart.

## Export and run

From the workspace root, set `SOURCE` to a checkpoint directory and
`TOKENIZER` to its native `tokenizer.json` or containing directory. The
output parent must exist outside the checkpoint. Use fresh output names.

```sh
cargo build --locked --release -p tnsr-hf
hf=target/release/tnsr-hf
out=$(mktemp -d "$PWD/target/native-ptq.XXXXXX")
for format in f32 q8_0 q4_0; do
    "$hf" quantize "$SOURCE" "$TOKENIZER" "$out/$format.gguf" \
        --format "$format" >"$out/$format.json"
done
"$hf" inspect "$out/q8_0.gguf"
"$hf" generate "$out/q8_0.gguf" 'fn main() {' --raw --tokens 4
```

To keep the tied embedding and output head at higher precision than the
other matrices, supply a separate embedding format.

```sh
"$hf" quantize "$SOURCE" "$TOKENIZER" "$out/mixed.gguf" \
    --format q4_0 --embedding-format q8_0
```

For a [quantization-aware training](quantization-aware-training.md)
checkpoint (`rust-qat`), export defaults to the saved deployment policy.
An explicit `--format` resets both roles, then `--embedding-format`
overrides the token table. Each flag accepts `f32`, `q8_0` and `q4_0`.

The exporter verifies the source descriptor and payload hashes, including any
optimizer, and checks the tokenizer digest against checkpoint state when
present. The source bundle is read into host memory. Optimizer storage is
released before packing. The destination contains model weights, configuration,
source model digest and tokenizer only. Export reopens a staged file, verifies
its digest, checks every tensor, compares each decoded row to the source and
constructs the CPU decoder before publishing without replacement.

The JSON report includes artifact and source digests, byte counts, unaligned
matrices retained in FP32, and per-matrix and aggregate weight errors.
`--max-rmse LIMIT` rejects publication if **any** packed matrix exceeds
that absolute weight RMSE. Pick a limit from a measured baseline for the
same model. A weight threshold alone cannot establish task accuracy.

## Layout and compatibility

- GGUF v3 stores the native `tnsr` architecture. Uniform exports retain
  version 1. Mixed exports use version 2 with `tnsr.format` for projections
  and `tnsr.embedding_format` for the shared token table. Native parameter
  names, packed QKV order, grouped-query heads, tied embeddings, layer reuse
  and local/global attention are preserved. Each logical layer has independent
  KV state. The decoder reads packed rows on demand and accumulates in FP32.
  Activations and KV stay FP32.
- Each eligible matrix row contains whole blocks of 32 weights. Q8_0 stores
  a binary16 scale and 32 signed bytes. Q4_0 stores a binary16 scale and
  16 bytes pairing columns `i` and `i + 16` in low and high nibbles.
  Vectors and matrices with incompatible widths stay FP32. A requested
  quantized export fails if no matrix qualifies. Nonfinite weights and
  unrepresentable scales fail conversion.
- Native GGUF requires the tnsr CPU runtime. A generic GGUF reader can
  inspect its tensors. Third-party Llama runtimes lack the native execution
  schedule. For compatible global, non-recurring models, use `export-hf`
  followed by `export-gguf --q4` or `--q8` for the Llama layout and keep
  the tokenizer sidecars. The packed CUDA decoder remains specific to Qwen.

## Independent checks

With the [local qualification Python dependencies](local-model-qualification.md),
run the independent GGUF reader and quantizer on all source tensors. Then
compare full final-prompt logits and up to four greedy tokens on six fixed
Rust prompts using the same CPU decoder.

```sh
for format in f32 q8_0 q4_0; do
    python3 ../tnsr-research/integrations/inference/check_native_ptq.py "$SOURCE" \
        "$out/$format.gguf" --format "$format"
done
python3 ../tnsr-research/integrations/inference/compare_native_ptq.py "$hf" \
    "$out/f32.gguf" "$out/q8_0.gguf" "$out/q4_0.gguf"
```

The [pilot results](benchmarks/native-ptq.json) use the verified step-149
Rust LM bundle with 125,854,464 parameters. All 114 tensor payloads in
each file matched the independent gguf 0.19.0 reference byte for byte.
The quantized files contain 81 packed matrices and 33 FP32 vectors.
Weight RMSE includes packed elements only. Logit RMSE covers all 16,384
scores per prompt. KL is the mean divergence from the FP32 distribution.

| Format | File bytes | Weight RMSE | Logit RMSE | Mean KL (nats) |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 503,599,008 | 0 | 0 | 0 |
| Q8_0 | 133,976,032 | 0.00010183 | 0.001950 | 0.00000146 |
| Q4_0 | 71,061,472 | 0.00170667 | 0.034289 | 0.00046677 |

The pilot repeated token 283 for every greedy step across all prompts and
formats. Agreement on these continuations provides little evidence about
coding quality. Check held-out loss and task performance on a stronger
checkpoint before choosing a deployment precision. The measurements cover
CPU correctness and storage. They do not establish a throughput improvement.
