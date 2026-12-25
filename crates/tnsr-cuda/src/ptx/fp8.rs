//! Native FP8 matrix multiplication. A program can be reused with different
//! tensors of the same shape and formats, including newly calibrated scales.
mod pack;
use super::{PtxTarget, executor::compile_decoder_kernel};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
pub use pack::Fp8Packer;
pub(super) use pack::fake_ir;
use std::sync::Arc;
use tnsr_core::fp8::{Fp8Config, Fp8Format, Fp8Tensor};
use tnsr_cuda_kernels::fp8::Linear;

/// A contiguous row-major FP8 payload in device memory and its single scale.
/// Padding bytes in the final word are ignored.
pub struct CudaFp8Tensor {
    words: CudaSlice<u32>,
    scale: CudaSlice<f32>,
    shape: Vec<usize>,
    format: Fp8Format,
    len: usize,
}

impl CudaFp8Tensor {
    pub(super) fn from_words(
        words: CudaSlice<u32>,
        shape: Vec<usize>,
        config: Fp8Config,
    ) -> Result<Self> {
        let len = shape
            .iter()
            .try_fold(1_usize, |n, &d| n.checked_mul(d))
            .context("FP8 tensor extent overflow")?;
        ensure!(
            len > 0 && words.len() == len.div_ceil(4),
            "invalid FP8 device extent"
        );
        let scale = words.stream().memcpy_stod(&[config.scale()])?;
        Ok(Self {
            words,
            scale,
            shape,
            format: config.format(),
            len,
        })
    }

    /// Copy a CPU tensor to a device, preserving all raw FP8 encodings.
    pub fn upload(stream: &Arc<CudaStream>, tensor: &Fp8Tensor) -> Result<Self> {
        let words: Vec<_> = tensor
            .bytes()
            .chunks(4)
            .map(|bytes| {
                let mut buf = [0; 4];
                buf[..bytes.len()].copy_from_slice(bytes);
                u32::from_le_bytes(buf)
            })
            .collect();
        Self::from_words(
            stream.memcpy_stod(&words)?,
            tensor.shape().to_vec(),
            tensor.config(),
        )
    }

    /// Read back only the logical FP8 bytes, excluding trailing padding.
    pub fn download(&self) -> Result<Vec<u8>> {
        let words = self.words.stream().memcpy_dtov(&self.words)?;
        Ok(words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .take(self.len)
            .collect())
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn format(&self) -> Fp8Format {
        self.format
    }

    /// Read back the current scale. Fails if dynamic calibration encountered
    /// a nonfinite input. Matrix multiplication consumes the scale on device.
    pub fn read_config(&self) -> Result<Fp8Config> {
        let scale = self.scale.stream().memcpy_dtov(&self.scale)?;
        Fp8Config::new(self.format, scale[0])
    }
}

/// A compiled SM89+ warp-level FP8 [M,K] times [N,K] transposed operation.
/// K must be a multiple of 32. Both FP8 formats are supported on either input.
pub struct Fp8Linear {
    stream: Arc<CudaStream>,
    spec: Linear,
    function: CudaFunction,
    launch: LaunchConfig,
}

fn spec(
    stream: &Arc<CudaStream>,
    input: &CudaFp8Tensor,
    weights: &CudaFp8Tensor,
) -> Result<Linear> {
    let ([m, k], [n, width]) = (input.shape(), weights.shape()) else {
        anyhow::bail!("FP8 linear requires two matrices")
    };
    ensure!(k == width, "FP8 linear inner dimension mismatch");
    for tensor in [input, weights] {
        ensure!(
            Arc::ptr_eq(stream.context(), tensor.words.context()),
            "FP8 linear context mismatch"
        );
    }
    Ok(Linear {
        m: *m,
        n: *n,
        k: *k,
        input: input.format,
        weights: weights.format,
    })
}

impl Fp8Linear {
    pub fn new(
        stream: &Arc<CudaStream>,
        input: &CudaFp8Tensor,
        weights: &CudaFp8Tensor,
    ) -> Result<Self> {
        let spec = spec(stream, input, weights)?;
        let launch = LaunchConfig {
            grid_dim: spec.grid()?,
            block_dim: Linear::BLOCK,
            shared_mem_bytes: 0,
        };
        ensure!(
            PtxTarget::from_context(stream.context())?.supports_fp8(),
            "native FP8 linear requires SM89 or newer"
        );
        let function = compile_decoder_kernel(stream, spec.ir()?)?;
        Ok(Self {
            stream: stream.clone(),
            spec,
            function,
            launch,
        })
    }

    /// Enqueue the operation with a caller-owned FP32 output of shape [M,N].
    pub fn run(
        &self,
        input: &CudaFp8Tensor,
        weights: &CudaFp8Tensor,
        output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        ensure!(
            spec(&self.stream, input, weights)? == self.spec,
            "FP8 linear shape or format changed"
        );
        ensure!(
            Arc::ptr_eq(self.stream.context(), output.context())
                && output.len() == self.spec.m * self.spec.n,
            "FP8 linear output mismatch"
        );
        let mut launch = self.stream.launch_builder(&self.function);
        launch
            .arg(&input.words)
            .arg(&weights.words)
            .arg(&input.scale)
            .arg(&weights.scale)
            .arg(output);
        // SAFETY: Shape and format match the compiled program. K consists
        // of full 32-byte groups, each scale is one FP32, and boundary warps
        // redirect out-of-range loads and guard stores to the M*N allocation.
        unsafe { launch.launch(self.launch) }.context("launch native FP8 linear")?;
        Ok(())
    }
}

/// Compile and launch once, retaining the result on the device. Use
/// [Fp8Linear] directly to reuse the program and output across launches.
pub fn linear(
    stream: &Arc<CudaStream>,
    input: &CudaFp8Tensor,
    weights: &CudaFp8Tensor,
) -> Result<CudaSlice<f32>> {
    let program = Fp8Linear::new(stream, input, weights)?;
    let mut output = stream.alloc_zeros(program.spec.m * program.spec.n)?;
    program.run(input, weights, &mut output)?;
    Ok(output)
}

#[cfg(test)]
mod tests;
