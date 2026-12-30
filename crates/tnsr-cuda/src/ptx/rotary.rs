//! Device-resident FP32 rotary decoder. Only compact step metadata and the
//! logits needed by the host sampler cross the bus during generation.
pub mod quantized;
use super::executor::compile_decoder_kernel as compile;
use anyhow::{Result, ensure};
use cudarc::{
    cublas::{
        CudaBlas, Gemm, GemmConfig,
        sys::{self, cublasOperation_t::*},
    },
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
};
use std::sync::Arc;
use tnsr_core::parameters::NamedParameters;
use tnsr_cuda_kernels::decoder::rotary::{RotaryStep, swiglu};

type Buffer = CudaSlice<f32>;

pub struct Config {
    pub width: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub capacity: usize,
    pub batch: usize,
    pub epsilon: f32,
    pub layers: usize,
    pub order: Vec<(usize, usize)>,
}

struct Layer {
    norm: Buffer,
    qkv: Buffer,
    out: Buffer,
    ffn: Buffer,
    pair: Buffer,
    down: Buffer,
}

struct Cache {
    layer: usize,
    window: usize,
    keys: Buffer,
    values: Buffer,
}

struct Kernels {
    embed: CudaFunction,
    norm: CudaFunction,
    rotate: CudaFunction,
    scan: Vec<CudaFunction>,
    gate: CudaFunction,
}

pub struct RotaryDevice {
    query_width: usize,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    config: Config,
    kernels: Kernels,
    windows: Vec<usize>,
    layers: Vec<Layer>,
    cache: Vec<Cache>,
    embedding: Buffer,
    final_norm: Buffer,
    angles: Buffer,
    meta: CudaSlice<u32>,
    prefixes: Vec<[u32; 3]>,
    x: Buffer,
    norm: Buffer,
    qkv: Buffer,
    query: Buffer,
    attention: Buffer,
    pair: Buffer,
    gate: Buffer,
    logits: Buffer,
}

fn linear(
    blas: &CudaBlas,
    rows: usize,
    weight: &Buffer,
    input: &Buffer,
    output: &mut Buffer,
    cols: usize,
    residual: bool,
) -> Result<()> {
    let inner = weight.len() / cols;
    ensure!(
        weight.len() == inner * cols && input.len() >= inner * rows && output.len() >= cols * rows,
        "rotary projection shape"
    );
    let (m, n, k) = (
        i32::try_from(cols)?,
        i32::try_from(rows)?,
        i32::try_from(inner)?,
    );
    // SAFETY: row-major X W^T is column-major W^T X. Leading dimensions
    // are those of the allocated (pre-transpose) buffers checked above.
    unsafe {
        blas.gemm(
            GemmConfig {
                transa: CUBLAS_OP_T,
                transb: CUBLAS_OP_N,
                m,
                n,
                k,
                alpha: 1.,
                lda: k,
                ldb: k,
                beta: if residual { 1. } else { 0. },
                ldc: m,
            },
            weight,
            input,
            output,
        )
    }?;
    Ok(())
}

impl RotaryDevice {
    pub fn new(c: Config, params: &NamedParameters, angles: &[f32]) -> Result<Self> {
        let width = c.width;
        Self::with_query_width(c, params, angles, width)
    }

    /// Decode a projection of `query_width` features into the residual
    /// stream of `c.width` features. Each KV head has the same size as a query head.
    pub fn with_query_width(
        c: Config,
        params: &NamedParameters,
        angles: &[f32],
        query_width: usize,
    ) -> Result<Self> {
        let attention_shape = RotaryStep {
            width: query_width,
            heads: c.heads,
            kv_heads: c.kv_heads,
            batch: c.batch,
            capacity: c.capacity,
        };
        let residual = attention_shape.residual(c.width)?;
        let (b, w, h) = (c.batch, c.width, c.hidden);
        let d = query_width / c.heads;
        let kv = d * c.kv_heads;
        ensure!(
            b <= 128
                && w <= 8192
                && (1..=65536).contains(&h)
                && (1..=1_048_576).contains(&c.vocab)
                && angles.len() == c.capacity * d
                && u32::try_from(b * c.capacity).is_ok()
                && !c.order.is_empty()
                && c.order.iter().all(|&(i, n)| i < c.layers && n > 0),
            "invalid decoder dimensions"
        );
        // cudarc's dynamic probe can panic on missing symbols in older
        // libraries. Surface that as an initialization error to the caller.
        // SAFETY: probe the same system CUDA library used by CudaBlas.
        let present = std::panic::catch_unwind(|| unsafe { sys::is_culib_present() })
            .map_err(|_| anyhow::anyhow!("incompatible cuBLAS, expected CUDA 12.9 symbols"))?;
        ensure!(
            present,
            "CUDA inference needs cuBLAS on the library search path"
        );
        let stream = CudaContext::new(0)?.new_stream()?;
        let blas = CudaBlas::new(stream.clone())?;
        let mut windows = Vec::new();
        let mut cache = Vec::new();
        for &(layer, limit) in &c.order {
            let limit = limit.min(c.capacity);
            let window = windows.iter().position(|n| *n == limit).unwrap_or_else(|| {
                windows.push(limit);
                windows.len() - 1
            });
            let len = b * c.capacity * kv;
            cache.push(Cache {
                layer,
                window,
                keys: stream.alloc_zeros(len)?,
                values: stream.alloc_zeros(len)?,
            });
        }
        let kernels = Kernels {
            embed: compile(&stream, residual.embedding()?)?,
            norm: compile(&stream, residual.norm(c.epsilon)?)?,
            rotate: compile(&stream, attention_shape.rotate()?)?,
            scan: (0..windows.len())
                .map(|i| compile(&stream, attention_shape.attention(i)?))
                .collect::<Result<_>>()?,
            gate: compile(&stream, swiglu(h)?)?,
        };
        let mut layers = Vec::new();
        for i in 0..c.layers {
            let values = |name: &str, shape: &[usize]| {
                params
                    .get(&format!("layer.{i}.{name}.weight"), shape)?
                    .values()
            };
            let upload = |name: &str, shape: &[usize]| -> Result<Buffer> {
                Ok(stream.memcpy_stod(&values(name, shape)?)?)
            };
            let mut pair = values("gate", &[h, w])?;
            pair.extend(values("up", &[h, w])?);
            layers.push(Layer {
                norm: upload("attn_norm", &[w])?,
                qkv: upload("qkv", &[query_width + 2 * kv, w])?,
                out: upload("out", &[w, query_width])?,
                ffn: upload("ffn_norm", &[w])?,
                pair: stream.memcpy_stod(&pair)?,
                down: upload("down", &[w, h])?,
            });
        }
        let embedding =
            stream.memcpy_stod(&params.get("token.weight", &[c.vocab, w])?.values()?)?;
        let final_norm = stream.memcpy_stod(&params.get("final_norm.weight", &[w])?.values()?)?;
        Ok(Self {
            query_width,
            embedding,
            final_norm,
            layers,
            kernels,
            cache,
            blas,
            angles: stream.memcpy_stod(angles)?,
            meta: stream.alloc_zeros(1 + 5 * b + 2 * windows.len())?,
            prefixes: Vec::new(),
            x: stream.alloc_zeros(b * w)?,
            norm: stream.alloc_zeros(b * w)?,
            qkv: stream.alloc_zeros(b * (query_width + 2 * kv))?,
            query: stream.alloc_zeros(b * query_width)?,
            attention: stream.alloc_zeros(b * query_width)?,
            pair: stream.alloc_zeros(b * 2 * h)?,
            gate: stream.alloc_zeros(b * h)?,
            logits: stream.alloc_zeros(b * c.vocab)?,
            config: c,
            stream,
            windows,
        })
    }

    /// Each lane borrows an immutable prefix from its leader and writes
    /// subsequent tokens only to its own slot.
    pub fn reset(&mut self, prefixes: &[(usize, usize)]) -> Result<()> {
        let c = &self.config;
        ensure!(
            !prefixes.is_empty() && prefixes.len() <= c.batch,
            "invalid batch"
        );
        self.prefixes.clear();
        for (lane, &(leader, len)) in prefixes.iter().enumerate() {
            ensure!(leader <= lane && len <= c.capacity, "invalid prefix");
            self.prefixes.push([
                u32::try_from(leader * c.capacity)?,
                u32::try_from((lane - leader) * c.capacity)?,
                u32::try_from(c.capacity - len)?,
            ]);
        }
        Ok(())
    }

    /// Inputs must use distinct lanes. Only the final 'read' rows
    /// require vocabulary projections, allowing prompt-only rows to skip them.
    pub fn step(&mut self, pos: usize, inputs: &[(usize, u32)], read: usize) -> Result<Vec<f32>> {
        let c = &self.config;
        let rows = inputs.len();
        ensure!(
            rows > 0 && rows <= self.prefixes.len() && pos < c.capacity && read <= rows,
            "invalid step"
        );
        let mut meta = vec![0; self.meta.len()];
        meta[0] = u32::try_from(pos)?;
        let mut seen = [false; 128];
        for (i, &(lane, token)) in inputs.iter().enumerate() {
            ensure!(
                lane < self.prefixes.len() && !seen[lane] && (token as usize) < c.vocab,
                "invalid token or lane"
            );
            seen[lane] = true;
            let offset = 1 + 2 * c.batch + 3 * i;
            meta[offset..offset + 3].copy_from_slice(&self.prefixes[lane]);
            meta[1 + 2 * i] = token;
            meta[2 + 2 * i] = u32::try_from(lane)?;
        }
        for (i, window) in self.windows.iter().enumerate() {
            let count = (*window).min(pos + 1);
            meta[1 + 5 * c.batch + 2 * i] = u32::try_from(pos + 1 - count)?;
            meta[2 + 5 * c.batch + 2 * i] = u32::try_from(count)?;
        }
        self.stream.memcpy_htod(&meta, &mut self.meta)?;
        let s = &self.stream;
        let k = &self.kernels;
        let (w, h, d) = (c.width, c.hidden, self.query_width / c.heads);
        let heads = rows * c.heads;
        macro_rules! launch {
            ($func:expr, $blocks:expr, $threads:expr, $($arg:expr),+) => {{
                let config = LaunchConfig {
                    grid_dim: (u32::try_from($blocks)?, 1, 1),
                    block_dim: (u32::try_from($threads)?, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args = s.launch_builder(&$func);
                $(args.arg($arg);)+
                // SAFETY: arguments match the generated Tile IR in decoder::rotary.
                // Each row, head and cache address is bounded by the validated
                // shapes and metadata above. All writes use one ordered stream.
                unsafe { args.launch(config) }?;
            }};
        }
        launch!(k.embed, rows, 128, &self.meta, &self.embedding, &mut self.x);
        for state in &mut self.cache {
            let l = &self.layers[state.layer];
            launch!(k.norm, rows, 32, &self.x, &l.norm, &mut self.norm);
            linear(
                &self.blas,
                rows,
                &l.qkv,
                &self.norm,
                &mut self.qkv,
                self.query_width + 2 * d * c.kv_heads,
                false,
            )?;
            launch!(
                k.rotate,
                heads,
                d / 2,
                &self.meta,
                &self.angles,
                &self.qkv,
                &mut self.query,
                &mut state.keys,
                &mut state.values
            );
            launch!(
                k.scan[state.window],
                heads,
                d.max(32).next_power_of_two(),
                &self.meta,
                &self.query,
                &state.keys,
                &state.values,
                &mut self.attention
            );
            linear(
                &self.blas,
                rows,
                &l.out,
                &self.attention,
                &mut self.x,
                w,
                true,
            )?;
            launch!(k.norm, rows, 32, &self.x, &l.ffn, &mut self.norm);
            linear(
                &self.blas,
                rows,
                &l.pair,
                &self.norm,
                &mut self.pair,
                2 * h,
                false,
            )?;
            let threads = 1usize << h.trailing_zeros().min(7);
            launch!(
                k.gate,
                rows * h / threads,
                threads,
                &self.pair,
                &mut self.gate
            );
            linear(&self.blas, rows, &l.down, &self.gate, &mut self.x, w, true)?;
        }
        if read == 0 {
            return Ok(Vec::new());
        }
        let x = self.x.slice((rows - read) * w..rows * w);
        launch!(k.norm, read, 32, &x, &self.final_norm, &mut self.norm);
        linear(
            &self.blas,
            read,
            &self.embedding,
            &self.norm,
            &mut self.logits,
            c.vocab,
            false,
        )?;
        Ok(s.memcpy_dtov(&self.logits.slice(..read * c.vocab))?)
    }
}
