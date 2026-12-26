# Quantization-aware training on CPU

Use `tnsr-hf qat` to fine-tune a native Rust decoder for a chosen weight
encoding. The default is Q4_0 projections and a Q8_0 tied token table.
For a model that already meets your quality target, [post-training
quantization](native-quantization.md) can produce the same layout directly.
For FP8 weight and activation rounding in a custom graph, see [scaled FP8](fp8.md).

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
- Add `--packed-moments` to `qat --init-from` to store Adam state in
  [8-bit blocks](resident-training.md#8-bit-optimizer-state). This works
  with either compute precision and any weight policy. Resume inherits
  the saved optimizer encoding. A dense resume rejects `--packed-moments`.
  The GGUF exporter reads the master weights and ignores optimizer state.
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
python3 ../tnsr-research/integrations/inference/check_native_ptq.py "$d/resumed" "$d/mixed.gguf" \
    --format q4_0 --embedding-format q8_0
```

The Python check requires the [qualification dependencies](local-model-qualification.md).
It compares packed payload bytes with an independent GGUF implementation.
`score` resets the KV cache per row and reports mean loss in nats per
target and perplexity. Evaluation rows can differ in length. The
`row_loss_nats` array preserves input order for paired comparisons. The optional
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
The CPU reference materializes rounded FP32 weights and uses FP32 Adam
state by default. Packed Adam expands 256 moment pairs at a time for FP32
arithmetic. It stages new weights and packed state for the entire update,
so peak memory also includes these buffers, gradients and activations.
The `tnsr-hf qat` command runs on CPU. CUDA graph execution remains experimental.
On an RTX 4080, the CUDA fake-quantization tests passed for changed
master weights, straight-through gradients and decoder loss and gradients.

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

## Compare fine-tuning on held-out code

Use the same `SOURCE` as above and set `CORPUS` to the native scaling corpus
directory containing the matching tokenizer and packed JSONL splits. The
[sampler](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/inference/compare_native_qat.py) draws one 33-ID
window per source document. All 32 predictions must have an active loss
mask and fall within one document. Sampling validation first excludes
those document hashes from the fine-tuning sample. Set `--train-rows` and
`--validation-rows` on `sample` to change the sample size.

```sh
tool=../tnsr-research/integrations/inference/compare_native_qat.py
d=$(mktemp -d "$PWD/target/quality.XXXXXX")
python3 "$tool" sample "$CORPUS" "$d/data" > "$d/inputs.json"
steps=$(jq -r '.train.rows' "$d/inputs.json")
for arm in dense qat; do
    if [ "$arm" = dense ]; then
        matrices=f32
        embedding=f32
    else
        matrices=q4_0
        embedding=q8_0
    fi
    "$hf" qat --init-from "$SOURCE" --data "$d/data/train.json" --output "$d/$arm" \
        --steps "$steps" --precision f32 --lr 0.0001 --start-step 0 \
        --matrices "$matrices" --embedding "$embedding" > "$d/$arm-training.json"
done
for arm in original-f32 baseline dense qat; do
    case "$arm" in
        original-f32) bundle=$SOURCE; matrices=f32; embedding=f32 ;;
        baseline) bundle=$SOURCE; matrices=q4_0; embedding=q8_0 ;;
        *) bundle=$d/$arm; matrices=q4_0; embedding=q8_0 ;;
    esac
    "$hf" quantize "$bundle" "$CORPUS/tokenizer.json" "$d/$arm.gguf" \
        --format "$matrices" --embedding-format "$embedding" > "$d/$arm-export.json"
    "$hf" score "$d/$arm.gguf" --data "$d/data/validation.json" > "$d/$arm-score.json"
done
python3 "$tool" compare "$d/dense-score.json" "$d/qat-score.json"
```

### Results on the 126M step-149 checkpoint

The [paired comparison](benchmarks/native-qat-quality.json) used the
scaling-v1 corpus. Each fine-tuning run started from the same FP32 weights
with fresh Adam state, a learning rate of 0.0001 and 12 updates on 384
targets. Validation covered 1,024 targets in 32 distinct documents.
Both trained exports matched the independent GGUF reference on all 114
tensors and occupied 77,352,960 bytes each.

| Training | Export | Loss (nats/target) | Perplexity |
| --- | --- | ---: | ---: |
| Original | FP32 | 8.760281 | 6,375.90 |
| Original | Q4_0 projections, Q8_0 embedding | 8.756904 | 6,354.41 |
| FP32 fine-tuning | Q4_0 projections, Q8_0 embedding | 8.678044 | 5,872.55 |
| QAT from update one | Q4_0 projections, Q8_0 embedding | 8.679789 | 5,882.81 |

FP32 fine-tuning followed by mixed export had lower loss on 27 of 32
documents. QAT increased mean loss by 0.001745 nats per target. A paired
bootstrap over the documents gave a 95% interval of +0.000955 to +0.002519
nats (10,000 resamples). This interval reflects evaluation sample variation
for this pair of checkpoints. It does not cover training variation across
seeds, learning rates or warmup schedules. The main improvement in this run
came from the extra training. Use FP32 fine-tuning followed by mixed export
as the baseline for future experiments.

The QAT job was interrupted during publication after writing the completed
step-12 files. A byte-identical copy of the staged bundle passed descriptor,
model, optimizer, configuration and state checksum checks. A separate
resume reached update 13. Only step 12 was used for comparison.

## CUDA graph verification

The CUDA backend lowers each fake quantization node to one warp per 32
weights. Each warp finds the block scale, simulates the signed codes and
writes reconstructed FP32 values. Q4_0 takes the sign of the first absolute
maximum. Rounding uses the unrounded scale for codes and the FP16 scale for
reconstruction. Gradients follow the core straight-through rule. The kernel
writes NaNs throughout a block with a nonfinite weight or an unrepresentable
scale. Check finiteness before updating parameters. The CPU reference reports
a conversion error directly.

For device-free verification, set `TNSR_PTXAS` to a CUDA assembler executable
to include PTX assembly. Without it, the tests still check the generated IR
and PTX. The scalar rounding test targets SM80. The differentiated graph and
one-layer decoder tests target SM89.

```sh
cargo test --locked -p tnsr-cuda-kernels --lib quantization
cargo test --locked -p tnsr-cuda --features cuda --lib -- fake_quantize_offline scalar_rounding
```

Run the two ignored tests on a CUDA device. They compare both formats against CPU output, exercise BF16 casts,
change master weights across replay, and compare decoder loss and parameter
gradients to the CPU reference.

```sh
cargo test --locked -p tnsr-cuda --features cuda --lib fake_quantize_cuda -- --ignored
```
