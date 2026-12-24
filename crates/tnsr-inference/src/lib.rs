//! Cached CPU and optional batched CUDA inference. Cache rotated keys and values by absolute
//! position within each request. Each logical depth has independent state,
//! even when multiple passes use the same physical layer weights.
//!
//! [Decoder::new] retains the full causal history. [Decoder::with_windows]
//! selects a recent suffix per logical depth. [Decoder::from_grouped_parameters]
//! supports compact key/value projections for grouped-query checkpoints.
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
mod linear;
mod session;
use anyhow::{Context, Result, ensure};
use cache::KvCache;
use linear::Linear;
pub use session::{GptSession, TokenSession};
use tnsr_core::parameters::NamedParameters;
use tnsr_nn::{RotaryDecoder, RotaryDecoderConfig};

struct Layer {
    attention_norm: Vec<f32>,
    qkv: Linear,
    out: Linear,
    ffn_norm: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// A single request stream with packed CPU weights and independent KV caches.
pub struct Decoder {
    config: RotaryDecoderConfig,
    embeddings: Vec<f32>,
    output: Linear,
    layers: Vec<Layer>,
    steps: Vec<(usize, KvCache)>,
    final_norm: Vec<f32>,
    rotations: Vec<(f32, f32)>,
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
    let half = config.width / config.heads / 2;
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
    ) {
        let mut qkv = self.qkv.project(&norm(x, &self.attention_norm, c.epsilon));
        let context = cache.attention(&mut qkv, c.width, c.heads, rotations, position);
        for (v, y) in x.iter_mut().zip(self.out.project(&context)) {
            *v += y;
        }
        let normalized = norm(x, &self.ffn_norm, c.epsilon);
        let mut gate = self.gate.project(&normalized);
        for (v, u) in gate.iter_mut().zip(self.up.project(&normalized)) {
            let z = (-v.abs()).exp();
            let sigmoid = if *v < 0. { z } else { 1. } / (1. + z);
            *v = (*v * sigmoid) * u;
        }
        for (v, y) in x.iter_mut().zip(self.down.project(&gate)) {
            *v += y;
        }
    }
}

impl Decoder {
    /// Pack a full causal decoder for cached CPU inference.
    pub fn new(model: &RotaryDecoder) -> Result<Self> {
        let depth = model.config().effective_layers()?;
        let mut windows = Vec::new();
        windows.try_reserve_exact(depth)?;
        windows.resize(depth, None);
        Self::with_windows(model, &windows)
    }

    /// One window per logical layer, including repeated passes. None attends
    /// globally, Some(n) includes the current token and n-1 recent positions.
    /// A local window changes attention semantics, never the RoPE position.
    pub fn with_windows(model: &RotaryDecoder, windows: &[Option<usize>]) -> Result<Self> {
        let config = model.config();
        Self::from_grouped_parameters(config, model.parameters(), model.kv_heads(), windows)
    }

    /// Pack a grouped-query decoder without expanding K/V weights or states.
    /// Q has config.heads heads; K and V each have kv_heads heads. Each packed
    /// projection has shape [width + 2 * kv_heads * head_dim, width] with
    /// Q, K and V in that order. Contiguous query groups share a KV head.
    pub fn from_grouped_parameters(
        config: RotaryDecoderConfig,
        params: &NamedParameters,
        kv_heads: usize,
        windows: &[Option<usize>],
    ) -> Result<Self> {
        config.parameter_count()?;
        ensure!(
            kv_heads > 0 && config.heads.is_multiple_of(kv_heads),
            "KV heads must divide query heads"
        );
        ensure!(
            windows.len() == config.effective_layers()? && !windows.contains(&Some(0)),
            "expected one nonzero window or None per logical layer"
        );
        ensure!(
            params.iter().count() == 2 + 7 * config.layers,
            "unexpected decoder parameters"
        );
        let w = config.width;
        let kv_width = (w / config.heads) * kv_heads;
        let mut steps = Vec::new();
        steps.try_reserve_exact(windows.len())?;
        for (index, &window) in config.layer_order()?.into_iter().zip(windows) {
            let limit = window
                .unwrap_or(config.max_sequence)
                .min(config.max_sequence);
            steps.push((index, KvCache::new(kv_width, limit)));
        }
        let hidden = config.hidden;
        let embeddings = params.get("token.weight", &[config.vocab, w])?.values()?;
        let output = Linear::new(&embeddings, w);
        let final_norm = params.get("final_norm.weight", &[w])?.values()?;
        let mut layers = Vec::new();
        for i in 0..config.layers {
            let get = |part: &str, shape: &[usize]| {
                params
                    .get(&format!("layer.{i}.{part}.weight"), shape)?
                    .values()
            };
            let linear = |part: &str, rows: usize, cols: usize| -> Result<Linear> {
                Ok(Linear::new(&get(part, &[rows, cols])?, cols))
            };
            layers.push(Layer {
                attention_norm: get("attn_norm", &[w])?,
                qkv: linear("qkv", w + 2 * kv_width, w)?,
                out: linear("out", w, w)?,
                ffn_norm: get("ffn_norm", &[w])?,
                gate: linear("gate", hidden, w)?,
                up: linear("up", hidden, w)?,
                down: linear("down", w, hidden)?,
            });
        }
        let rotations = rotation_table(config, config.max_sequence)?;
        Ok(Self {
            config,
            embeddings,
            output,
            layers,
            steps,
            final_norm,
            rotations,
            position: 0,
            prompt: Vec::new(),
            prompt_logits: Vec::new(),
        })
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
        self.prompt.clear();
        self.prompt_logits.clear();
        for (_, cache) in &mut self.steps {
            cache.keys.clear();
            cache.values.clear();
        }
    }

    /// Rewind to the exact same prefix when sampling multiple answers. Only
    /// prompt state survives. Neither response tokens nor RNG state are shared.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        session::validate_prompt(self, tokens)?;
        // Recompute if a response overwrote any part of a prompt ring.
        // This keeps local caches bounded even across many sampled branches.
        if tokens == self.prompt
            && (self.position == tokens.len()
                || self.steps.iter().all(|(_, c)| self.position <= c.limit))
        {
            self.position = tokens.len();
            for (_, cache) in &mut self.steps {
                let len = self.position.min(cache.limit) * cache.width;
                cache.keys.truncate(len);
                cache.values.truncate(len);
            }
            return Ok(self.prompt_logits.clone());
        }
        self.reset();
        let logits = self.append(tokens)?;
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
        // Reserve all layers before mutating the live prefix.
        for (_, cache) in &mut self.steps {
            cache.reserve(self.position + tokens.len())?;
        }
        let mut x = Vec::new();
        x.try_reserve_exact(
            c.width
                .checked_mul(tokens.len())
                .context("input shape overflow")?,
        )?;
        for &token in tokens {
            let start = token as usize * c.width;
            x.extend_from_slice(&self.embeddings[start..start + c.width]);
        }
        for (index, cache) in &mut self.steps {
            self.layers[*index].apply(cache, &mut x, c, &self.rotations, self.position);
        }
        self.position += tokens.len();
        let last = &x[x.len() - c.width..];
        Ok(self
            .output
            .project(&norm(last, &self.final_norm, c.epsilon)))
    }
}

#[cfg(test)]
mod tests;

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub use cuda::CudaDecoder;
