//! Single-stream packed rotary inference. Weights stay in K-block storage.
//! FP32 activations are bounded by CHUNK and KV by the configured context.
mod plan;
mod projection;
use super::{Buffer, compile};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
pub use packed::Format as PackedFormat;
pub use plan::{LayerWeights, MemoryPlan, PackedMatrix, Weights};
use projection::{Programs, Projection, grid};
use std::sync::Arc;
use tnsr_cuda_kernels::decoder::{
    packed,
    rotary::{RotaryStep, swiglu},
};

/// Arithmetic used by full prompt chunks. Short chunks, decode and the
/// final vocabulary projection always use the original FP32 dot products.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedPrefill {
    #[default]
    F32,
    /// Experimental. Round operands to BF16 and accumulate in FP32.
    Bf16,
}

const CHUNK: usize = 32;
const _: () = assert!(CHUNK == packed::Linear::BF16_TILE);
const PARTS: usize = 16;
const SPLIT_AT: usize = 512;
const _: () = assert!(PARTS <= CHUNK && CHUNK <= SPLIT_AT);

fn merge(shape: &RotaryStep) -> Result<crate::tile::TileIR> {
    tnsr_cuda_kernels::decoder::MergeScan {
        rows: shape.heads,
        columns: shape.width / shape.heads,
        partitions: PARTS,
        dtype: crate::tile::DType::F32,
        raw_partials: false,
    }
    .ir()
}

struct Layer {
    norm: Buffer,
    qkv: [Projection; 3],
    out: Projection,
    ffn: Buffer,
    pair: [Projection; 2],
    down: Projection,
    keys: Buffer,
    values: Buffer,
}

struct Kernels {
    embed: CudaFunction,
    norm: CudaFunction,
    rotate: CudaFunction,
    scan: CudaFunction,
    partials: CudaFunction,
    merge: CudaFunction,
    gate: CudaFunction,
}

pub struct Device {
    stream: Arc<CudaStream>,
    shape: RotaryStep,
    vocab: usize,
    hidden: usize,
    position: usize,
    layers: Vec<Layer>,
    kernels: Kernels,
    embedding: CudaSlice<u8>,
    angles: Buffer,
    final_norm: Buffer,
    output: Projection,
    meta: CudaSlice<u32>,
    x: Buffer,
    residual: Buffer,
    norm: Buffer,
    qkv: Buffer,
    query: Buffer,
    attention: Buffer,
    pair: Buffer,
    gate: Buffer,
    logits: Buffer,
}

impl Device {
    /// Validate the full layout, including packed row lengths, before
    /// acquiring the device. Delay building the RoPE table until admission.
    pub fn new(
        weights: Weights<'_>,
        reserve_bytes: usize,
        angles: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<Self> {
        Self::new_with_prefill(weights, reserve_bytes, PackedPrefill::F32, angles)
    }

    pub fn new_with_prefill(
        weights: Weights<'_>,
        reserve_bytes: usize,
        prefill: PackedPrefill,
        angles: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let plan = weights.plan()?;
        let shape = weights.shape();
        let (w, h) = (weights.width, weights.hidden);
        let d = w / shape.heads;
        let kv = shape.kv_heads * d;
        let stride = w + 2 * kv;
        let n = shape.capacity.min(CHUNK);
        let context = CudaContext::new(0).context("initialize packed CUDA decoder on device 0")?;
        context.bind_to_thread()?;
        plan.check(cudarc::driver::result::mem_get_info()?.0, reserve_bytes)?;
        if prefill == PackedPrefill::Bf16 {
            let target = crate::ptx::PtxTarget::from_context(&context)?;
            ensure!(
                target.matmul_capabilities().bf16,
                "BF16 prefill requires SM 8.0 or newer"
            );
            ensure!(
                n == CHUNK && kv.is_multiple_of(CHUNK),
                "BF16 prefill requires at least {CHUNK} positions and aligned KV widths"
            );
        }
        let stream = context.new_stream()?;
        let kernels = Kernels {
            embed: compile(&stream, packed::embedding(weights.embedding.format, w)?)?,
            norm: compile(&stream, shape.norm(weights.epsilon)?)?,
            rotate: compile(&stream, shape.rotate_chunk()?)?,
            scan: compile(&stream, shape.attention_chunk()?)?,
            partials: compile(&stream, shape.attention_partials(PARTS)?)?,
            merge: compile(&stream, merge(&shape)?)?,
            gate: compile(&stream, swiglu(h)?)?,
        };
        let angles = angles()?;
        ensure!(
            angles.len() == shape.capacity * d && angles.iter().all(|a| a.is_finite()),
            "invalid rotary table"
        );
        let mut programs = Programs::new(prefill);
        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in weights.layers {
            let mut project = |j: usize, offset: usize| {
                programs.upload(
                    &stream,
                    layer.qkv[j],
                    stride,
                    offset,
                    Some(layer.biases[j].as_slice()),
                    false,
                )
            };
            let qkv = [project(0, 0)?, project(1, w)?, project(2, w + kv)?];
            layers.push(Layer {
                norm: stream.memcpy_stod(&layer.attention_norm)?,
                qkv,
                out: programs.upload(&stream, layer.attention_out, w, 0, None, true)?,
                ffn: stream.memcpy_stod(&layer.ffn_norm)?,
                pair: [
                    programs.upload(&stream, layer.gate_up[0], 2 * h, 0, None, false)?,
                    programs.upload(&stream, layer.gate_up[1], 2 * h, h, None, false)?,
                ],
                down: programs.upload(&stream, layer.down, w, 0, None, true)?,
                keys: stream.alloc_zeros(shape.capacity * kv)?,
                values: stream.alloc_zeros(shape.capacity * kv)?,
            });
        }
        let device = Self {
            shape,
            kernels,
            layers,
            position: 0,
            vocab: weights.vocab,
            hidden: h,
            embedding: stream.memcpy_stod(weights.embedding.data)?,
            angles: stream.memcpy_stod(&angles)?,
            final_norm: stream.memcpy_stod(&weights.final_norm)?,
            // The vocabulary head only consumes the last row.
            output: Programs::default().upload(
                &stream,
                weights.output,
                weights.vocab,
                0,
                None,
                false,
            )?,
            meta: stream.alloc_zeros(1 + 2 * n)?,
            x: stream.alloc_zeros(n * w)?,
            residual: stream.alloc_zeros(n * w)?,
            norm: stream.alloc_zeros(n * w)?,
            qkv: stream.alloc_zeros(n * stride)?,
            query: stream.alloc_zeros(n * w)?,
            attention: stream.alloc_zeros(n * w)?,
            pair: stream.alloc_zeros(n * 2 * h)?,
            gate: stream.alloc_zeros(n * h)?,
            logits: stream.alloc_zeros(weights.vocab)?,
            stream,
        };
        device.stream.synchronize()?;
        Ok(device)
    }

    pub fn reset(&mut self) {
        self.position = 0;
    }
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn rewind(&mut self, length: usize) -> Result<()> {
        ensure!(
            length <= self.position,
            "cannot extend CUDA cache by rewinding"
        );
        self.position = length;
        Ok(())
    }

    /// Replace the suffix starting at an already materialized position.
    /// A failed launch makes the old cache unusable. Only the final row
    /// needs a vocabulary projection and device-to-host transfer.
    pub fn forward(&mut self, start: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(
            start <= self.position
                && !tokens.is_empty()
                && tokens.len() <= self.shape.capacity - start
                && tokens.iter().all(|&id| (id as usize) < self.vocab),
            "invalid packed CUDA input"
        );
        self.reset();
        let mut offset = start;
        for chunk in tokens.chunks(CHUNK) {
            self.chunk(offset, chunk)?;
            offset += chunk.len();
        }
        let last = (tokens.len() - 1) % CHUNK;
        let w = self.shape.width;
        let x = self.x.slice(last * w..(last + 1) * w);
        let mut launch = self.stream.launch_builder(&self.kernels.norm);
        launch.arg(&x).arg(&self.final_norm).arg(&mut self.norm);
        // SAFETY: One complete row and one norm vector, each of length w.
        unsafe {
            launch.launch(grid(1, 1, 32)?)?;
        }
        self.output
            .apply(&self.stream, 1, &self.norm, None, &mut self.logits)?;
        let scores = self.stream.memcpy_dtov(&self.logits)?;
        ensure!(
            scores.iter().all(|s| s.is_finite()),
            "nonfinite packed CUDA logits"
        );
        self.position = offset;
        Ok(scores)
    }

    fn chunk(&mut self, start: usize, tokens: &[u32]) -> Result<()> {
        let n = tokens.len();
        let shape = &self.shape;
        let d = shape.width / shape.heads;
        let heads = n * shape.heads;
        let stream = &self.stream;
        let k = &self.kernels;
        let mut meta = [0u32; 1 + 2 * CHUNK];
        meta[0] = u32::try_from(start)?;
        for (i, &id) in tokens.iter().enumerate() {
            meta[1 + 2 * i] = id;
        }
        stream.memcpy_htod(&meta[..1 + 2 * n], &mut self.meta)?;
        macro_rules! launch {
            ($func:expr, $grid:expr, $($arg:expr),+) => {{
                let mut launch=stream.launch_builder(&$func);
                $(launch.arg($arg);)+
                // SAFETY: Shapes and token IDs were checked before launch.
                // Live rows fit CHUNK, positions fit capacity, and the single
                // stream orders every KV write before the causal read.
                unsafe {launch.launch($grid)?;}
            }};
        }
        launch!(
            k.embed,
            grid(shape.width / 256, n, 32)?,
            &self.embedding,
            &self.embedding,
            &self.meta,
            &mut self.x
        );
        for l in &mut self.layers {
            launch!(k.norm, grid(n, 1, 32)?, &self.x, &l.norm, &mut self.norm);
            for p in &l.qkv {
                p.apply(stream, n, &self.norm, None, &mut self.qkv)?;
            }
            launch!(
                k.rotate,
                grid(heads, 1, d / 2)?,
                &self.meta,
                &self.angles,
                &self.qkv,
                &mut self.query,
                &mut l.keys,
                &mut l.values
            );
            let threads = d.max(32).next_power_of_two();
            if n == 1 && start + 1 >= SPLIT_AT {
                // Rotation has consumed QKV and norm. Reuse these buffers
                // for PARTS * width partials and PARTS * heads statistics.
                // At this length they both hold at least CHUNK * width.
                launch!(
                    k.partials,
                    grid(heads * PARTS, 1, threads)?,
                    &self.meta,
                    &self.query,
                    &l.keys,
                    &l.values,
                    &mut self.norm,
                    &mut self.qkv
                );
                launch!(
                    k.merge,
                    grid(heads, 1, threads)?,
                    &self.norm,
                    &self.qkv,
                    &mut self.attention
                );
            } else {
                launch!(
                    k.scan,
                    grid(heads, 1, threads)?,
                    &self.meta,
                    &self.query,
                    &l.keys,
                    &l.values,
                    &mut self.attention
                );
            }
            l.out.apply(
                stream,
                n,
                &self.attention,
                Some(&self.x),
                &mut self.residual,
            )?;
            launch!(
                k.norm,
                grid(n, 1, 32)?,
                &self.residual,
                &l.ffn,
                &mut self.norm
            );
            for p in &l.pair {
                p.apply(stream, n, &self.norm, None, &mut self.pair)?;
            }
            launch!(
                k.gate,
                grid(n * self.hidden / 128, 1, 128)?,
                &self.pair,
                &mut self.gate
            );
            l.down
                .apply(stream, n, &self.gate, Some(&self.residual), &mut self.x)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
