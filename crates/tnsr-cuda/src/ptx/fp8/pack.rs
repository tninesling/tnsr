use super::*;
use crate::tile::TileIR;
use tnsr_cuda_kernels::fp8_conversion;
use tnsr_cuda_kernels::fp8_conversion::CalibrationPass;

pub(in crate::ptx) fn fake_ir(
    target: PtxTarget,
    shape: &[usize],
    config: Fp8Config,
) -> Result<TileIR> {
    ensure!(
        target.supports_fp8(),
        "native FP8 fake quantization requires SM89 or newer"
    );
    fp8_conversion::fake_quantize(shape, config)
}

/// Reusable FP32 to packed FP8 conversion on an existing CUDA stream.
/// The destination owns its scale. No host readback or unpacked copy is needed.
pub struct Fp8Packer {
    stream: Arc<CudaStream>,
    len: usize,
    format: Fp8Format,
    function: CudaFunction,
    launch: LaunchConfig,
    calibration: Vec<Pass>,
}

struct Pass {
    function: CudaFunction,
    launch: LaunchConfig,
    partial: Option<CudaSlice<f32>>,
}

impl Fp8Packer {
    pub fn new(stream: &Arc<CudaStream>, len: usize, format: Fp8Format) -> Result<Self> {
        ensure!(
            PtxTarget::from_context(stream.context())?.supports_fp8(),
            "native FP8 packing requires SM89 or newer"
        );
        let ir = fp8_conversion::pack(len, format)?;
        let launch = crate::ptx::target::pointwise_launch_config(u32::try_from(len.div_ceil(4))?);
        Ok(Self {
            stream: stream.clone(),
            len,
            format,
            function: compile_decoder_kernel(stream, ir)?,
            launch,
            calibration: Vec::new(),
        })
    }

    /// Recompute the per-tensor scale before each launch. Scratch buffers
    /// stay on the device and are reused. Nonfinite inputs yield a NaN scale.
    pub fn new_dynamic(stream: &Arc<CudaStream>, len: usize, format: Fp8Format) -> Result<Self> {
        let mut packer = Self::new(stream, len, format)?;
        let mut input_len = len;
        loop {
            let pass = CalibrationPass { input_len, format };
            let output = pass.output_len();
            packer.calibration.push(Pass {
                function: compile_decoder_kernel(stream, pass.ir()?)?,
                launch: LaunchConfig {
                    grid_dim: (u32::try_from(output)?, 1, 1),
                    block_dim: CalibrationPass::BLOCK,
                    shared_mem_bytes: 0,
                },
                partial: if output > 1 {
                    Some(stream.alloc_zeros(output)?)
                } else {
                    None
                },
            });
            if output == 1 {
                return Ok(packer);
            }
            input_len = output;
        }
    }

    pub fn run(&mut self, input: &CudaSlice<f32>, out: &mut CudaFp8Tensor) -> Result<()> {
        ensure!(
            input.len() == self.len && out.len == self.len && out.format == self.format,
            "FP8 pack length or format mismatch"
        );
        ensure!(
            Arc::ptr_eq(input.context(), self.stream.context())
                && Arc::ptr_eq(out.words.context(), self.stream.context()),
            "FP8 pack context mismatch"
        );
        let mut source = input;
        for pass in &mut self.calibration {
            let mut launch = self.stream.launch_builder(&pass.function);
            let target = pass.partial.as_mut().unwrap_or(&mut out.scale);
            launch.arg(source).arg(&mut *target);
            // SAFETY: each warp reads a guarded chunk of the prior pass
            // and writes one value. The final pass writes a single scale.
            unsafe { launch.launch(pass.launch) }.context("calibrate FP8 tensor")?;
            if let Some(partial) = &pass.partial {
                source = partial;
            }
        }
        let mut launch = self.stream.launch_builder(&self.function);
        launch.arg(input).arg(&out.scale).arg(&mut out.words);
        // SAFETY: inputs match the compiled extent, scale has one entry,
        // and each lane writes one allocated word with guarded tail reads.
        unsafe { launch.launch(self.launch) }.context("pack FP8 tensor")?;
        Ok(())
    }
}

impl CudaFp8Tensor {
    /// Quantize a device-resident FP32 tensor. Use [Fp8Packer] to reuse
    /// the program and destination for later inputs of the same extent.
    pub fn quantize(input: &CudaSlice<f32>, shape: Vec<usize>, config: Fp8Config) -> Result<Self> {
        let mut packer = Fp8Packer::new(input.stream(), input.len(), config.format())?;
        Self::pack_new(input, shape, config, &mut packer)
    }

    /// Fit a scale to this device input and pack it without host readback.
    pub fn quantize_dynamic(
        input: &CudaSlice<f32>,
        shape: Vec<usize>,
        format: Fp8Format,
    ) -> Result<Self> {
        let mut packer = Fp8Packer::new_dynamic(input.stream(), input.len(), format)?;
        Self::pack_new(input, shape, Fp8Config::new(format, 1.)?, &mut packer)
    }

    fn pack_new(
        input: &CudaSlice<f32>,
        shape: Vec<usize>,
        config: Fp8Config,
        packer: &mut Fp8Packer,
    ) -> Result<Self> {
        ensure!(
            shape.iter().try_fold(1_usize, |n, &d| n.checked_mul(d)) == Some(input.len()),
            "FP8 pack shape mismatch"
        );
        let stream = input.stream();
        let words = stream.alloc_zeros(input.len().div_ceil(4))?;
        let mut packed = Self::from_words(words, shape, config)?;
        packer.run(input, &mut packed)?;
        Ok(packed)
    }
}
