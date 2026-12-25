# Scaled FP8

Use `tnsr::fp8` for a packed CPU tensor, a reference linear operation and
per-tensor calibration. Use `TensorExpr::fake_quantize_fp8` to train with
FP8 rounding. For a device-resident projection, opt into
`tnsr::ptx::fp8` with the `cuda` feature. See [native FP8 training](fp8-training.md) to opt into FP8 forward and
backward products in the mixed trainer. Ordinary matmuls, GGUF export
and default decoder training keep their existing behavior.

## Rounding and training

Each tensor has one positive finite FP32 scale. To encode, divide by the
scale and round once to the nearest FP8 value with ties to even. Overflow
and infinities saturate to the largest finite magnitude. Signed zero and
subnormal codes are supported. Decoding multiplies by the scale.

| Format | Maximum finite magnitude | Smallest positive subnormal | Raw special codes |
| --- | ---: | ---: | --- |
| E4M3 | 448 | 2⁻⁹ | NaN |
| E5M2 | 57,344 | 2⁻¹⁶ | NaN and infinity |

`Fp8Config::calibrate` fits the absolute maximum of a finite sample to the
format's range. An all-zero sample gets scale one. The result stays fixed
until you recalibrate. Store the configuration alongside any raw bytes.
`Fp8Tensor::from_bytes` preserves all bit patterns, including E5M2 infinities.

```rust
use tnsr::fp8::{Fp8Config, Fp8Format::E4M3, Fp8Tensor};
use tnsr::tensor::{Parameter, TensorExpr};

let values = vec![0.7, -0.1, 0.4, 0.2, 0.5, -0.9];
let w_cfg = Fp8Config::calibrate(E4M3, &values)?;
let packed = Fp8Tensor::quantize(&values, vec![2, 3], w_cfg)?;
let w = Parameter::new(values, vec![2, 3]);
let x_cfg = Fp8Config::new(E4M3, 1.0 / 128.0)?;
let x = TensorExpr::input("x", vec![1, 3]).fake_quantize_fp8(x_cfg)?;
let weights = TensorExpr::from(w).fake_quantize_fp8(w_cfg)?;
let y = x.matmul(weights.transpose());
```

The graph node returns reconstructed FP32 values and passes the incoming
gradient through unchanged, including at saturation. It reads the current
master every execution. The scale has no gradient. Place the node before
any BF16 cast. CPU and CUDA graph execution both support this operation.
The [weight-only QAT command](quantization-aware-training.md) retains its
existing Q4_0 and Q8_0 policies.

## Native CUDA projection

For a contiguous FP32 device input and a packed CPU weight matrix, use
the following sequence on an SM89 or newer device. Here `stream` is an
`Arc<CudaStream>`, `input` is a `CudaSlice<f32>` and `weights` is an
`Fp8Tensor` with shape `[N,K]`.

```rust
use tnsr::fp8::Fp8Format::E4M3;
use tnsr::ptx::fp8::{CudaFp8Tensor, linear};

let w = CudaFp8Tensor::upload(&stream, &weights)?;
let x = CudaFp8Tensor::quantize_dynamic(&input, vec![m, k], E4M3)?;
let output = linear(&stream, &x, &w)?;
```

The operation computes `[M,K] × [N,K]ᵀ → [M,N]`. K must be a multiple
of 32. One warp computes a 16×8 output tile. Edge warps keep every lane
active for MMA and guard the final stores. Either operand can use either
format. The kernel accumulates decoded codes in FP32, then multiplies by
the input scale and the weight scale in that order. The CPU reference
`Fp8Tensor::linear` follows this scaling order. Reduction order and the
placement of scaling can cause differences from a fake-quantized graph.

Reuse `Fp8Linear` with an allocated FP32 output for repeated calls. Its
shape and formats are fixed, while the scales are read at launch.
`Fp8Packer::new` uses the destination's existing scale.
`Fp8Packer::new_dynamic` reduces the current absolute maximum in groups
of 256 and writes the new scale on the GPU before packing. Reuse the
packer to retain intermediate allocations. Nonfinite samples produce a
NaN scale that propagates to the output. Explicit `read_config()` copies
one scale to the host and rejects that case. The graph fake quantizer
always uses its configured scale.

## Checks

For CPU tests and a read-only reconstruction check on a Safetensors
weight file, run the following from the workspace root.

```sh
cargo test -p tnsr-core -p tnsr-ptx -p tnsr-cuda-kernels --lib fp8
cargo run --release -p tnsr-io --example fp8_calibration -- "$SOURCE/model.safetensors"
```

The example uses one scale per physical matrix and compares each packed
reconstruction bit for bit to fake quantization. On the step-149 native
decoder checkpoint, 81 matrices contained 125,829,120 values. E4M3 had
relative L2 error 0.027360 with 366 nonzero values rounded to zero.
E5M2 had relative L2 error 0.054866 with zero such values. Relative L2
means the norm of the combined weight error divided by the original
weight norm. Measure held-out loss separately before choosing a format
for deployment.

For offline assembly, point `TNSR_PTXAS` at a recent assembler. The
tests also check the generated instructions without an assembler.

```sh
TNSR_PTXAS=/usr/local/cuda/bin/ptxas cargo test -p tnsr-cuda --features cuda,fusion --lib fp8
```

When an SM89+ GPU is free, run the hardware parity tests first.
They cover partial words, repeated calibration, forward and backward
graph execution, mixed-format matrix products with partial tiles, and
resident training restart parity.

```sh
cargo test -p tnsr-cuda --features cuda,fusion --lib fp8 -- --ignored --test-threads=1
cargo run --release -p tnsr-cuda --features cuda --example bench_fp8
```

The benchmark checks exact integer projections before timing. It reports
the median CUDA event duration per call for nine batches of 50 calls.
The three columns cover resident packed inputs, fixed-scale activation
packing plus projection, and dynamic calibration plus packing plus
projection. Allocation, compilation, transfers and validation are excluded.
These are isolated projection timings. End-to-end throughput and training
quality require separate measurements.
