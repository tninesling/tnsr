//! Device-only block compression. Encode into unpublished storage and call
//! [PackedMoment::check] before swapping it into the committed state.
use super::kernels::Kernels;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DeviceSlice, LaunchConfig,
    PushKernelArg,
};
use std::sync::Arc;
use tnsr_cuda_kernels::optimizer::quantized as ir;
use tnsr_training::quantized::{BLOCK_SIZE, MomentKind, QuantizedMoment};

const _: () = assert!(BLOCK_SIZE == ir::BLOCK);
pub struct MomentCodec {
    stream: Arc<CudaStream>,
    len: usize,
    kind: MomentKind,
    config: LaunchConfig,
    pack: CudaFunction,
    unpack: CudaFunction,
    check: CudaFunction,
}

pub struct PackedMoment {
    len: usize,
    kind: MomentKind,
    pub(super) words: CudaSlice<u32>,
    pub(super) scales: CudaSlice<f32>,
}

impl PackedMoment {
    pub(super) fn alloc(
        stream: &Arc<CudaStream>,
        len: usize,
        kind: MomentKind,
    ) -> Result<PackedMoment> {
        Ok(PackedMoment {
            len,
            kind,
            words: stream.alloc_zeros(len.div_ceil(4))?,
            scales: stream.alloc_zeros(len.div_ceil(BLOCK_SIZE))?,
        })
    }
    pub(super) fn upload(
        stream: &Arc<CudaStream>,
        len: usize,
        kind: MomentKind,
        source: &QuantizedMoment,
    ) -> Result<PackedMoment> {
        ensure!(
            source.element_count() == len && source.kind() == kind,
            "incompatible packed checkpoint"
        );
        Ok(PackedMoment {
            len,
            kind,
            words: stream.memcpy_stod(source.words())?,
            scales: stream.memcpy_stod(source.scales())?,
        })
    }

    pub fn storage_bytes(&self) -> usize {
        (self.words.len() + self.scales.len()) * 4
    }

    /// Read one f32 per block. Invalid input and underflow are marked with
    /// negative scales. Overflowing decoded extrema are invalid as well.
    pub fn check(&self) -> Result<()> {
        let scales = self.scales.stream().memcpy_dtov(&self.scales)?;
        let bound = match self.kind {
            MomentKind::First => 127.,
            MomentKind::Second => 255.,
        };
        ensure!(
            scales.iter().all(|&s| s >= 0. && (s * bound).is_finite()),
            "invalid quantized moment block"
        );
        Ok(())
    }
    pub fn download(&self) -> Result<QuantizedMoment> {
        let stream = self.words.stream();
        QuantizedMoment::from_parts(
            self.kind,
            self.len,
            stream.memcpy_dtov(&self.words)?,
            stream.memcpy_dtov(&self.scales)?,
        )
    }
}

impl MomentCodec {
    pub fn new(stream: Arc<CudaStream>, len: usize, kind: MomentKind) -> Result<Self> {
        ensure!(
            len > 0 && u32::try_from(len).is_ok(),
            "invalid moment length"
        );
        let signed = kind == MomentKind::First;
        let compiled = Kernels::compile(
            stream.context(),
            vec![
                ir::encode(len, signed)?,
                ir::decode(len, signed)?,
                ir::check(len, signed)?,
            ],
        )?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(len.div_ceil(BLOCK_SIZE))?, 1, 1),
            block_dim: (u32::try_from(ir::THREADS)?, 1, 1),
            shared_mem_bytes: 0,
        };
        Ok(Self {
            len,
            kind,
            stream,
            config,
            pack: compiled.module.load_function(&compiled.names[0])?,
            unpack: compiled.module.load_function(&compiled.names[1])?,
            check: compiled.module.load_function(&compiled.names[2])?,
        })
    }
    /// Enqueue a one-float health flag on the same stream. Only zero
    /// admits this staged state. Aggregate the flags before publishing.
    pub fn enqueue_check(&self, src: &PackedMoment, flag: &mut CudaViewMut<'_, f32>) -> Result<()> {
        ensure!(flag.len() == 1, "quantized health needs one output");
        self.validate(src, self.len, flag.stream())?;
        let mut launch = self.stream.launch_builder(&self.check);
        launch.arg(&src.scales).arg(flag);
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            ..self.config
        };
        // SAFETY: exactly one warp strides the checked scales buffer. Only
        // lane zero writes to the validated single-element health view.
        unsafe { launch.launch(config) }.context("check compressed moment")?;
        Ok(())
    }

    pub fn alloc(&self) -> Result<PackedMoment> {
        PackedMoment::alloc(&self.stream, self.len, self.kind)
    }
    pub fn upload(&self, source: &QuantizedMoment) -> Result<PackedMoment> {
        PackedMoment::upload(&self.stream, self.len, self.kind, source)
    }
    fn validate(&self, packed: &PackedMoment, len: usize, stream: &Arc<CudaStream>) -> Result<()> {
        ensure!(
            packed.kind == self.kind && packed.len == self.len && len == self.len,
            "incompatible quantized moment"
        );
        ensure!(
            Arc::ptr_eq(self.stream.context(), packed.words.context())
                && Arc::ptr_eq(self.stream.context(), stream.context()),
            "quantized moment context mismatch"
        );
        Ok(())
    }

    /// Enqueue compression without reading any device memory back to the host.
    pub fn encode(&self, source: &CudaView<'_, f32>, dst: &mut PackedMoment) -> Result<()> {
        self.validate(dst, source.len(), source.stream())?;
        let mut launch = self.stream.launch_builder(&self.pack);
        launch.arg(source).arg(&mut dst.words).arg(&mut dst.scales);
        // SAFETY: the private packed buffers match the validated length. The
        // full warp writes one scale and only in-range bytes of this block.
        unsafe { launch.launch(self.config) }.context("encode moment")?;
        Ok(())
    }
    pub fn decode(&self, src: &PackedMoment, dst: &mut CudaViewMut<'_, f32>) -> Result<()> {
        self.validate(src, dst.len(), dst.stream())?;
        let mut launch = self.stream.launch_builder(&self.unpack);
        launch.arg(&src.words).arg(&src.scales).arg(dst);
        // SAFETY: the input and output extents are checked above. Each lane
        // writes only its own in-range values and both inputs are immutable.
        unsafe { launch.launch(self.config) }.context("decode moment")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
