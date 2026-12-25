# Benchmark records

The repository includes benchmark tools, human-readable reports, compact result
JSON, and small audit/provenance manifests. The current training comparison is
summarized in [transformer-training-scorecard.json](transformer-training-scorecard.json)
and explained in [the parity report](../transformer-training-parity.md).

The [FP8 and 8-bit AdamW comparison](../fp8-training.md#rtx-4080-results)
includes [32M](rotary-adamw-32m.json) and [126M](rotary-adamw-126m.json)
step traces with and without FP8 weight caching.

For inference, see the [Qwen CUDA and llama.cpp trials](../qwen-throughput.md),
[native Rust LM quantization](../native-quantization.md),
[CPU quantization-aware training and restart checks](../quantization-aware-training.md),
[paired QAT and post-training export results](native-qat-quality.json)
and the [SmolLM2 FP32 and Q8_0 comparison](../quantization-comparison.md).

Large captures are intentionally excluded from Git: full raw performance/parity
JSON reports and their compressed copies, raw tensor archives, profiler captures,
generated PTX/logs, and duplicate source snapshots. Existing local copies are
preserved. [local-artifacts.json](local-artifacts.json) records the hashes of the
omitted top-level reports. No external artifact upload is implied by a manifest
or checksum.

Checkout paths in the published records are relative to the repository root. The
`../forty-five` and `../tnsr-benchmarks` paths identify sibling checkouts.
Machine-specific Python installation paths are recorded as `python3.12`.
Hardware models and driver versions describe the original measurements.

In the training evidence, `sha256.json` and `manifest.json` cover the published
copies, including the files with normalized paths. The `plan_sha256` and
`attestation_sha256` fields inside historical audits still identify the original
inputs used during qualification. Their digests can differ from those of the
published copies.

Audit records retain the original measurement scope and limitations.
References to excluded archives or ignored `target/`
paths describe locally retained evidence; those files are not supplied by a
fresh checkout. Historical measurements whose raw data were already unavailable
remain explicitly labeled in the reports. Reproduction requires rerunning the
documented tools or separately obtaining the matching artifacts.

See [the decoder-training benchmark instructions](../transformer-training-performance.md)
for the model, numerical gates, dependencies, and reproduction commands.
