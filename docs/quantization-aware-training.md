# Quantization-aware training on CPU

Use `tnsr-hf qat` to fine-tune a native Rust decoder for a chosen weight
encoding. The default is Q4_0 projections and a Q8_0 tied token table.
For a model that already meets your quality target, [post-training
quantization](native-quantization.md) can produce the same layout directly.

## Train, resume and export

Set `SOURCE` to a verified `rust-lm` or `rust-grpo` Safetensors bundle with
a tokenizer digest. Set `TOKENIZER` to the matching native v1 tokenizer
file or directory. Run from the workspace root. These short example rows
use the step-149 pilot vocabulary. Replace them with token IDs from your
own tokenizer for training and a disjoint set for evaluation.

```sh
cargo build --locked --release -p tnsr-hf
hf=target/release/tnsr-hf
d=$(mktemp -d "$PWD/target/qat.XXXXXX")
printf '%s\n' '[[922, 2681, 97, 5208, 897, 5208], [8735, 32, 312, 5845, 49, 44]]' > "$d/rows.json"
printf '%s\n' '[[351, 1737, 8401, 7283, 2194, 93], [2222, 80, 3033, 11104, 120, 298], [13354, 1659, 672, 32, 735, 940]]' > "$d/eval.json"

"$hf" qat --init-from "$SOURCE" --data "$d/rows.json" --output "$d/one" \
    --matrices q4_0 --embedding q8_0 --precision f32 --lr 0.0001 --steps 1
"$hf" qat --resume "$d/one" --data "$d/rows.json" --output "$d/resumed" --steps 1
"$hf" quantize "$d/resumed" "$TOKENIZER" "$d/mixed.gguf"
"$hf" score "$d/mixed.gguf" --data "$d/eval.json" \
    --check-against "$d/resumed" --max-logit-error 0.001
```

- Each update takes one equal-length training row in cyclic order. The loss
  averages next-token predictions within the row. Supply 2 through
  `max_sequence + 1` IDs per row, all in vocabulary. Training reads all rows
  into memory. The caller is responsible for tokenizing them correctly.
- `--steps` counts additional updates. `--init-from` loads weights and starts
  fresh Adam state. `--start-step N` leaves weights dense for the first N
  updates of this run. The default is zero. `--precision bf16` optionally
  simulates BF16 compute rounding independently of the storage policy.
- Each invocation publishes a new `rust-qat` bundle outside the source.
  It saves FP32 master parameters, Adam moments, completed step, settings,
  schedule, source identity and tokenizer and data digests. Resume inherits
  the settings and checks the exact training file bytes, including whitespace.
  Changing precision, learning rate, policy or schedule on resume fails.
- `quantize` uses the saved target policy even during warmup. Keep the
  Safetensors bundle to resume. The GGUF file contains inference weights
  and the tokenizer. To export the FP32 master weights, pass `--format f32`.

## Verify the result

Compare a continuous run to the resumed bundle. For a matched control,
fine-tune with both weight roles set to FP32, then export using the same
mixed policy. Keep the learning rate, rows and update count fixed.

```sh
"$hf" qat --init-from "$SOURCE" --data "$d/rows.json" --steps 2 --output "$d/full"
diff -qr "$d/full" "$d/resumed"
"$hf" qat --init-from "$SOURCE" --data "$d/rows.json" --steps 2 \
    --matrices f32 --embedding f32 --output "$d/control"
"$hf" quantize "$d/control" "$TOKENIZER" "$d/control.gguf" \
    --format q4_0 --embedding-format q8_0
"$hf" score "$d/control.gguf" --data "$d/eval.json" --check-against "$d/control"
python3 integrations/inference/check_native_ptq.py "$d/resumed" "$d/mixed.gguf" \
    --format q4_0 --embedding-format q8_0
```

The Python check requires the [qualification dependencies](local-model-qualification.md).
It compares packed payload bytes with an independent GGUF implementation.
`score` resets the KV cache per row and reports mean loss in nats per
target and perplexity. Evaluation rows can differ in length. The optional
reference check verifies the export source and compares every vocabulary
logit to a full forward pass with the export policy and FP32 compute.
The logit limit tests runtime agreement. Assess model quality separately
with held-out data and task metrics.

## How training simulates export

`tnsr_core::quantization::WeightPolicy` selects a format per physical matrix.
The decoder applies `TensorExpr::fake_quantize` before transposes and BF16
casts. Lookup and output projection share the same rounded embedding.
Repeated layers reuse rounded parameters. Vectors and incomplete rows stay
dense. A requested quantized policy must have at least one eligible matrix.

Each forward pass recomputes signed codes in blocks of 32 from the current
FP32 masters using the exporter's rounding function. Reconstruction uses
the stored FP16 scale. The backward pass uses an identity straight-through
estimator, including at saturated codes. The decoder exposes
`qat_forward`, `qat_weighted_loss` and `qat_chunked_weighted_loss`.
The CPU reference path materializes rounded FP32 weights and retains FP32
optimizer state. Budget memory for both plus gradients and activations.
CUDA execution of fake quantization is unsupported.

## Step-149 CPU smoke test

The [recorded pilot](benchmarks/native-qat.json) used a 125,854,464-parameter
Rust LM. Two updates in one run and two split by a restart produced identical
per-step metrics and byte-identical checkpoint files. All three mixed exports
matched independent GGUF encoding on all 114 tensors. Each mixed file was
77,352,960 bytes, with 80 Q4_0 matrices, one Q8_0 token table and 33
FP32 vectors.

| Training before mixed export | Held-out loss (nats/target) | Max absolute logit error vs simulated export |
| --- | ---: | ---: |
| Original checkpoint | 8.656064 | 0 |
| Two FP32 updates | 8.454217 | 0 |
| Two QAT updates | 8.455046 | 0 |

Each comparison covered 245,760 logits. The pilot used ten training targets
and fifteen evaluation targets. The FP32 control scored slightly better here.
This sample is too small to establish a quality advantage for either method.
