//! Cached CPU and optional batched CUDA inference. Cache rotated keys and values by absolute
//! position within each request. Each logical depth has independent state,
//! even when multiple passes use the same physical layer weights.
//!
//! [Decoder::new] retains the full causal history. [Decoder::with_windows]
//! selects a recent suffix per logical depth. [Decoder::from_grouped_parameters]
//! supports compact key/value projections for grouped-query checkpoints.
//! [Decoder::from_matrices_with_windows] applies the same attention policy
//! to externally encoded matrices.
//!
//! Use [TokenSession] when code only needs last-position logits for one
//! request. [GptSession] adapts a learned-position GPT, and [Decoder]
//! implements the same contract for rotary models.
//!
//! ```
//! use tnsr_inference::TokenSession;
//! fn continue_prompt(session: &mut dyn TokenSession) -> anyhow::Result<Vec<f32>> {
//!     let _ = session.prefill(&[1, 2])?;
//!     session.append(&[3])
//! }
//! ```
mod cache;
mod latent;
mod linear;
mod matrix;
pub mod scheduler;
mod session;
use anyhow::{Context, Result, ensure};
use cache::KvCache;
pub use matrix::Matrix;
use matrix::{Embedding, Projection};
pub use session::{GptSession, TokenSession};
use std::sync::Arc;
use tnsr_core::parameters::NamedParameters;
use tnsr_nn::{KvProjection, RotaryDecoder, RotaryDecoderConfig};

struct Layer {
    attention_norm: Vec<f32>,
    qkv: Projection,
    qkv_bias: Option<Vec<f32>>,
    latent: Option<latent::Latent>,
    out: Projection,
    ffn_norm: Vec<f32>,
    gate: Projection,
    up: Projection,
    down: Projection,
}

struct PackedModel {
    embeddings: Embedding,
    output: Projection,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    rotations: Vec<(f32, f32)>,
}

/// A single request stream with shared immutable CPU weights and independent KV caches.
pub struct Decoder {
    config: RotaryDecoderConfig,
    weights: Arc<PackedModel>,
    steps: Vec<(usize, KvCache)>,
    reused: usize,
    position: usize,
    prompt: Vec<u32>,
    prompt_logits: Vec<f32>,
}

fn norm(x: &[f32], scale: &[f32], epsilon: f32) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    let width = scale.len() as f32;
    for row in x.chunks_exact(scale.len()) {
        // Match SimpleExecutor's FP32 ReduceMean, including order of division.
        let mean: f32 = row.iter().map(|v| v * v / width).sum();
        let inv = ((mean + epsilon).ln() * -0.5).exp();
        y.extend(row.iter().zip(scale).map(|(v, s)| v * inv * s));
    }
    y
}

fn rotation_table(config: RotaryDecoderConfig, capacity: usize) -> Result<Vec<(f32, f32)>> {
    let half = config.head_width() / 2;
    let mut rotations = Vec::new();
    rotations.try_reserve_exact(capacity.checked_mul(half).context("RoPE size overflow")?)?;
    for pos in 0..capacity {
        for i in 0..half {
            let freq = f64::from(config.theta).powf(-(i as f64) / half as f64);
            let (sin, cos) = (pos as f64 * freq).sin_cos();
            rotations.push((sin as f32, cos as f32));
        }
    }
    Ok(rotations)
}

impl Layer {
    fn apply(
        &self,
        cache: &mut KvCache,
        x: &mut [f32],
        c: RotaryDecoderConfig,
        rotations: &[(f32, f32)],
        position: usize,
    ) -> Result<()> {
        let mut qkv = self
            .qkv
            .project(&norm(x, &self.attention_norm, c.epsilon))?;
        if let Some(bias) = &self.qkv_bias {
            for row in qkv.chunks_exact_mut(bias.len()) {
                for (value, offset) in row.iter_mut().zip(bias) {
                    *value += offset;
                }
            }
        }
        let context = match &self.latent {
            Some(mla) => mla.attention(cache, &mut qkv, c, rotations, position),
            None => cache.attention(
                &mut qkv,
                c.heads * c.head_width(),
                c.heads,
                rotations,
                position,
            ),
        };
        for (v, y) in x.iter_mut().zip(self.out.project(&context)?) {
            *v += y;
        }
        let normalized = norm(x, &self.ffn_norm, c.epsilon);
        let mut gate = self.gate.project(&normalized)?;
        for (v, u) in gate.iter_mut().zip(self.up.project(&normalized)?) {
            let z = (-v.abs()).exp();
            let sigmoid = if *v < 0. { z } else { 1. } / (1. + z);
            *v = (*v * sigmoid) * u;
        }
        for (v, y) in x.iter_mut().zip(self.down.project(&gate)?) {
            *v += y;
        }
        Ok(())
    }
}

fn global_windows(config: RotaryDecoderConfig) -> Result<Vec<Option<usize>>> {
    let depth = config.effective_layers()?;
    let mut windows = Vec::new();
    windows.try_reserve_exact(depth)?;
    windows.resize(depth, None);
    Ok(windows)
}

struct AttentionPlan {
    kv_width: usize,
    steps: Vec<(usize, KvCache)>,
}

impl AttentionPlan {
    fn new(
        config: RotaryDecoderConfig,
        kv_heads: usize,
        windows: &[Option<usize>],
    ) -> Result<Self> {
        Self::projected(config, KvProjection::Grouped(kv_heads), windows)
    }

    fn projected(
        config: RotaryDecoderConfig,
        projection: KvProjection,
        windows: &[Option<usize>],
    ) -> Result<Self> {
        config.projection_parameter_count(projection)?;
        ensure!(
            windows.len() == config.effective_layers()? && !windows.contains(&Some(0)),
            "expected one nonzero window or None per logical layer"
        );
        let (kv_width, value_width) = match projection {
            KvProjection::Grouped(kv) => (config.head_width() * kv, config.head_width() * kv),
            KvProjection::Latent(rank) => (config.head_width() / 2, rank),
        };
        let mut steps = Vec::new();
        steps.try_reserve_exact(windows.len())?;
        for (index, &window) in config.layer_order()?.into_iter().zip(windows) {
            let limit = window
                .unwrap_or(config.max_sequence)
                .min(config.max_sequence);
            steps.push((
                index,
                KvCache {
                    value_width,
                    ..KvCache::new(kv_width, limit)
                },
            ));
        }
        Ok(Self { kv_width, steps })
    }
}

impl Decoder {
    /// Pack a full causal decoder for cached CPU inference.
    pub fn new(model: &RotaryDecoder) -> Result<Self> {
        Self::with_windows(model, &global_windows(model.config())?)
    }

    /// One window per logical layer, including repeated passes. None attends
    /// globally, Some(n) includes the current token and n-1 recent positions.
    /// A local window changes attention semantics, never the RoPE position.
    pub fn with_windows(model: &RotaryDecoder, windows: &[Option<usize>]) -> Result<Self> {
        Self::pack(
            model.config(),
            model.parameters(),
            model.projection(),
            windows,
            None,
            None,
        )
    }

    /// Pack a grouped-query decoder without expanding K/V weights or states.
    /// Q has config.heads heads; K and V each have kv_heads heads. Each packed
    /// projection has shape [(heads + 2 * kv_heads) * head_dim, width] with
    /// Q, K and V in that order. Contiguous query groups share a KV head.
    pub fn from_grouped_parameters(
        config: RotaryDecoderConfig,
        params: &NamedParameters,
        kv_heads: usize,
        windows: &[Option<usize>],
    ) -> Result<Self> {
        Self::from_projections(config, params, kv_heads, windows, None, None)
    }

    /// Optional untied output rows [vocab, width] and one packed Q/K/V bias
    /// per physical layer. Biases are applied before rotary encoding.
    pub fn from_projections(
        config: RotaryDecoderConfig,
        params: &NamedParameters,
        kv_heads: usize,
        windows: &[Option<usize>],
        output: Option<&[f32]>,
        biases: Option<&[Vec<f32>]>,
    ) -> Result<Self> {
        Self::pack(
            config,
            params,
            KvProjection::Grouped(kv_heads),
            windows,
            output,
            biases,
        )
    }

    fn pack(
        config: RotaryDecoderConfig,
        params: &NamedParameters,
        projection: KvProjection,
        windows: &[Option<usize>],
        output: Option<&[f32]>,
        biases: Option<&[Vec<f32>]>,
    ) -> Result<Self> {
        let AttentionPlan { kv_width, steps } =
            AttentionPlan::projected(config, projection, windows)?;
        let per_layer = match projection {
            KvProjection::Latent(_) => 9,
            KvProjection::Grouped(_) => 7,
        };
        ensure!(
            params.iter().count() == 2 + per_layer * config.layers,
            "unexpected decoder parameters"
        );
        let w = config.width;
        let q = config.heads * config.head_width();
        if let Some(biases) = biases {
            ensure!(
                biases.len() == config.layers
                    && biases
                        .iter()
                        .all(|b| b.len() == q + 2 * kv_width && b.iter().all(|x| x.is_finite())),
                "invalid QKV projection biases"
            );
        }
        if let Some(output) = output {
            ensure!(
                output.len() == config.vocab * w && output.iter().all(|x| x.is_finite()),
                "invalid output projection"
            );
        }
        let hidden = config.hidden;
        let embeddings = params.get("token.weight", &[config.vocab, w])?.values()?;
        let output = Projection::new(output.unwrap_or(&embeddings), w);
        let final_norm = params.get("final_norm.weight", &[w])?.values()?;
        let mut layers = Vec::new();
        for i in 0..config.layers {
            let get = |part: &str, shape: &[usize]| {
                params
                    .get(&format!("layer.{i}.{part}.weight"), shape)?
                    .values()
            };
            let linear = |part: &str, rows: usize, cols: usize| -> Result<Projection> {
                Ok(Projection::new(&get(part, &[rows, cols])?, cols))
            };
            let (qkv, latent) = match projection {
                KvProjection::Grouped(_) => (linear("qkv", q + 2 * kv_width, w)?, None),
                KvProjection::Latent(rank) => (
                    linear("mla_down", q + kv_width + rank, w)?,
                    Some(latent::Latent {
                        norm: get("mla_norm", &[rank])?,
                        up: get("mla_up", &[q + q / 2, rank])?,
                    }),
                ),
            };
            layers.push(Layer {
                attention_norm: get("attn_norm", &[w])?,
                qkv,
                latent,
                qkv_bias: biases.map(|b| b[i].clone()),
                out: linear("out", w, q)?,
                ffn_norm: get("ffn_norm", &[w])?,
                gate: linear("gate", hidden, w)?,
                up: linear("up", hidden, w)?,
                down: linear("down", w, hidden)?,
            });
        }
        let mut rotary = config;
        if matches!(projection, KvProjection::Latent(_)) {
            rotary.head_dim = Some(config.head_width() / 2);
        }
        let rotations = rotation_table(rotary, config.max_sequence)?;
        let weights = PackedModel {
            embeddings: Embedding::Dense(embeddings),
            output,
            layers,
            final_norm,
            rotations,
        };
        Ok(Self::empty(config, Arc::new(weights), steps))
    }

    fn empty(
        config: RotaryDecoderConfig,
        weights: Arc<PackedModel>,
        steps: Vec<(usize, KvCache)>,
    ) -> Self {
        Self {
            config,
            weights,
            steps,
            reused: 0,
            position: 0,
            prompt: Vec::new(),
            prompt_logits: Vec::new(),
        }
    }

    /// Start an empty session at this exact weight revision. No request state
    /// (tokens, KV storage, logits or sampling history) crosses the boundary.
    pub fn fork(&self) -> Self {
        let steps = self
            .steps
            .iter()
            .map(|(i, c)| {
                (
                    *i,
                    KvCache {
                        value_width: c.value_width,
                        ..KvCache::new(c.width, c.limit)
                    },
                )
            })
            .collect();
        Self::empty(self.config, Arc::clone(&self.weights), steps)
    }

    /// Number of prompt tokens skipped by the most recent successful prefill.
    pub fn reused_tokens(&self) -> usize {
        self.reused
    }

    /// Bytes occupied by live key and value elements at all logical layers.
    pub fn cache_bytes(&self) -> usize {
        self.steps
            .iter()
            .map(|(_, c)| (c.keys.len() + c.values.len()) * size_of::<f32>())
            .sum()
    }

    /// Bytes reserved by the K/V vectors, excluding model weights, RoPE and scratch.
    pub fn allocated_cache_bytes(&self) -> usize {
        self.steps
            .iter()
            .map(|(_, c)| (c.keys.capacity() + c.values.capacity()) * size_of::<f32>())
            .sum()
    }

    /// Drop the live prefix while keeping its backing storage for the next call.
    pub fn reset(&mut self) {
        self.position = 0;
        self.reused = 0;
        self.prompt.clear();
        self.prompt_logits.clear();
        for (_, cache) in &mut self.steps {
            cache.keys.clear();
            cache.values.clear();
        }
    }

    /// Replace the current request. Reuse an exact leading sequence from the
    /// previous prompt within this session, never tokens from its response.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_chunked(tokens, 128)
    }

    /// Process at most `chunk_size` token rows per forward pass. Only the
    /// final row needs a vocabulary projection. Call [Self::reset] first to
    /// disable reuse when switching isolation scopes.
    pub fn prefill_chunked(&mut self, tokens: &[u32], chunk_size: usize) -> Result<Vec<f32>> {
        ensure!(chunk_size > 0, "empty prefill chunk size");
        session::validate_prompt(self, tokens)?;
        let mut shared = tokens
            .iter()
            .zip(&self.prompt)
            .take_while(|(a, b)| a == b)
            .count();
        if shared == tokens.len() && tokens.len() != self.prompt.len() {
            // We only retained logits at the end of the previous prompt.
            shared -= 1;
        }
        if shared != self.position && self.steps.iter().any(|(_, c)| self.position > c.limit) {
            // Rewinding a wrapped ring would require evicted rows.
            shared = 0;
        }
        self.position = shared;
        self.reused = shared;
        for (_, cache) in &mut self.steps {
            let len = shared.min(cache.limit) * cache.width;
            cache.keys.truncate(len);
            cache
                .values
                .truncate(shared.min(cache.limit) * cache.value_width);
        }
        if shared == tokens.len() {
            return Ok(self.prompt_logits.clone());
        }
        self.prompt.clear();
        self.prompt_logits.clear();
        let logits = self.forward(&tokens[shared..], chunk_size)?;
        self.prompt.extend_from_slice(tokens);
        self.prompt_logits.clone_from(&logits);
        Ok(logits)
    }

    /// Decode one or more tokens and return the final position's logits.
    pub fn append(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let c = self.config;
        ensure!(
            !tokens.is_empty()
                && tokens.len() <= c.max_sequence - self.position
                && tokens.iter().all(|&t| (t as usize) < c.vocab),
            "invalid decoder input"
        );
        self.forward(tokens, tokens.len())
    }

    fn forward(&mut self, tokens: &[u32], chunk_size: usize) -> Result<Vec<f32>> {
        let result = self.forward_chunks(tokens, chunk_size);
        if result.is_err() {
            // A fallible row reader may fail after some logical layers advanced.
            self.reset();
        }
        result
    }

    fn forward_chunks(&mut self, tokens: &[u32], chunk_size: usize) -> Result<Vec<f32>> {
        let c = self.config;
        let model = &self.weights;
        // Reserve all layers before mutating the live prefix.
        for (_, cache) in &mut self.steps {
            cache.reserve(self.position + tokens.len())?;
        }
        let mut x = Vec::new();
        x.try_reserve_exact(
            c.width
                .checked_mul(tokens.len().min(chunk_size))
                .context("input shape overflow")?,
        )?;
        for chunk in tokens.chunks(chunk_size) {
            x.clear();
            for &token in chunk {
                model.embeddings.append(&mut x, token as usize, c.width)?;
            }
            for (index, cache) in &mut self.steps {
                model.layers[*index].apply(cache, &mut x, c, &model.rotations, self.position)?;
            }
            self.position += chunk.len();
        }
        let last = &x[x.len() - c.width..];
        model
            .output
            .project(&norm(last, &model.final_norm, c.epsilon))
    }
}

#[cfg(test)]
mod tests;

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub use cuda::CudaDecoder;

#[cfg(feature = "cuda")]
mod quantized;
#[cfg(feature = "cuda")]
pub use quantized::{
    CudaMemoryPlan, CudaPlan, CudaSession, PackedFormat, PackedMatrix, PackedPrefill,
};
