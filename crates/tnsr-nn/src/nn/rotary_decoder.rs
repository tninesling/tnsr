//! Bias-free pre-norm decoder with tied embeddings and causal attention.
use super::{RotaryEmbedding, rms_norm, silu, softmax};
use crate::{
    parameters::NamedParameters,
    tensor::{IndexTensor, Shape, TensorExpr, ValueDType},
};
use anyhow::{Context, Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, btree_map::Entry};
use tnsr_core::quantization::{WeightFormat, WeightPolicy};

type Tensor = TensorExpr<f32>;

mod latent;

/// Parameterization of the key and value paths. The query path retains
/// one vector per head in both cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvProjection {
    /// Full MHA when the number of KV heads equals the number of queries.
    Grouped(usize),
    /// Shared normalized KV latent plus a decoupled rotary key.
    Latent(usize),
}

/// Reuse the parameters of a contiguous block of decoder layers. Each pass
/// receives the preceding hidden state, including its full gradient history.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerLoop {
    /// First physical layer in the block (zero-based, inclusive).
    pub start: usize,
    /// First physical layer after the block (exclusive).
    pub end: usize,
    /// Total number of passes through the block. One preserves dense execution.
    pub repeats: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RotaryDecoderConfig {
    pub vocab: usize,
    /// Number of distinct parameter sets for the transformer layers.
    pub layers: usize,
    /// Fixed-depth recurrence, omitted in dense model archives.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_loop: Option<LayerLoop>,
    pub width: usize,
    pub heads: usize,
    /// Override the default width / heads. The output projection maps
    /// heads * head_dim features back to the residual width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<usize>,
    pub hidden: usize,
    pub max_sequence: usize,
    pub theta: f32,
    pub epsilon: f32,
}

impl RotaryDecoderConfig {
    /// The context ceiling describes positions. Dense training memory depends on actual input length.
    pub const RUST_126M: Self = Self {
        vocab: 16_384,
        layers: 16,
        layer_loop: None,
        width: 768,
        heads: 12,
        head_dim: None,
        hidden: 2048,
        max_sequence: 8192,
        theta: 10_000.,
        epsilon: 1e-5,
    };

    /// Number of layer applications, including every pass of a shared block.
    pub fn effective_layers(self) -> Result<usize> {
        ensure!(self.layers > 0, "decoder needs at least one layer");
        let mut depth = self.layers;
        if let Some(block) = self.layer_loop {
            ensure!(
                block.start < block.end && block.end <= self.layers,
                "loop range {}..{} must be nonempty and within {} layers",
                block.start,
                block.end,
                self.layers
            );
            ensure!(block.repeats > 0, "loop needs at least one pass");
            depth = (block.end - block.start)
                .checked_mul(block.repeats - 1)
                .and_then(|extra| self.layers.checked_add(extra))
                .context("effective decoder depth overflow")?;
        }
        std::alloc::Layout::array::<usize>(depth).context("decoder layer order too large")?;
        Ok(depth)
    }

    /// Physical parameter index at each logical depth. Each entry needs its
    /// own KV cache even when its parameters are reused at other depths.
    pub fn layer_order(self) -> Result<Vec<usize>> {
        let mut order = Vec::new();
        order.try_reserve_exact(self.effective_layers()?)?;
        if let Some(block) = self.layer_loop {
            order.extend(0..block.start);
            for _ in 0..block.repeats {
                order.extend(block.start..block.end);
            }
            order.extend(block.end..self.layers);
        } else {
            order.extend(0..self.layers);
        }
        Ok(order)
    }

    /// Features per head. Invalid configurations are rejected by parameter_shapes.
    pub fn head_width(self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.width.checked_div(self.heads).unwrap_or(0))
    }

    /// Native physical tensor names and shapes. Repeated logical layers share
    /// one parameter set and the output head shares the token embedding.
    pub fn parameter_shapes(self, kv_heads: usize) -> Result<Vec<(String, Shape)>> {
        self.projection_shapes(KvProjection::Grouped(kv_heads))
    }

    /// Parameter names and shapes for the selected KV representation.
    pub fn projection_shapes(self, projection: KvProjection) -> Result<Vec<(String, Shape)>> {
        self.effective_layers()?;
        let w = self.width;
        let d = self.head_width();
        ensure!(
            self.heads > 0
                && w > 0
                && (self.head_dim.is_some() || w.is_multiple_of(self.heads))
                && d > 0
                && d.is_multiple_of(2),
            "need an even number of features per head"
        );
        ensure!(
            self.hidden > 0
                && self.max_sequence > 0
                && self.vocab > 1
                && u32::try_from(self.vocab).is_ok(),
            "invalid decoder dimensions"
        );
        ensure!(
            self.theta > 1.
                && self.theta.is_finite()
                && self.epsilon > 0.
                && self.epsilon.is_finite(),
            "invalid RoPE or RMSNorm settings"
        );
        match projection {
            KvProjection::Grouped(kv_heads) => ensure!(
                kv_heads > 0 && self.heads.is_multiple_of(kv_heads),
                "KV heads must be a positive divisor of query heads"
            ),
            KvProjection::Latent(rank) => ensure!(
                (1..=w).contains(&rank) && d.is_multiple_of(4),
                "MLA requires rank in 1..=width and head width divisible by four"
            ),
        }
        w.checked_mul(3).context("QKV width overflow")?;
        let attention = self
            .heads
            .checked_mul(d)
            .context("attention width overflow")?;
        ensure!(
            attention <= w,
            "attention projection exceeds residual width"
        );

        let mut specs = vec![
            ("token.weight".into(), vec![self.vocab, w]),
            ("final_norm.weight".into(), vec![w]),
        ];
        let per_layer = if matches!(projection, KvProjection::Latent(_)) {
            9
        } else {
            7
        };
        specs.try_reserve(
            self.layers
                .checked_mul(per_layer)
                .context("layer count overflow")?,
        )?;
        for i in 0..self.layers {
            let mut add =
                |name: &str, shape| specs.push((format!("layer.{i}.{name}.weight"), shape));
            add("attn_norm", vec![w]);
            match projection {
                KvProjection::Grouped(kv_heads) => {
                    add("qkv", vec![attention + 2 * d * kv_heads, w])
                }
                KvProjection::Latent(rank) => {
                    add("mla_down", vec![attention + d / 2 + rank, w]);
                    add("mla_norm", vec![rank]);
                    add("mla_up", vec![attention + attention / 2, rank]);
                }
            }
            for (name, shape) in [
                ("out", vec![w, attention]),
                ("ffn_norm", vec![w]),
                ("gate", vec![self.hidden, w]),
                ("up", vec![self.hidden, w]),
                ("down", vec![w, self.hidden]),
            ] {
                add(name, shape);
            }
        }
        Ok(specs)
    }

    pub fn parameter_count(self) -> Result<usize> {
        self.parameter_count_with_kv_heads(self.heads)
    }

    /// Parameter count with a compact packed key/value projection.
    pub fn parameter_count_with_kv_heads(self, kv_heads: usize) -> Result<usize> {
        self.projection_parameter_count(KvProjection::Grouped(kv_heads))
    }

    pub fn projection_parameter_count(self, projection: KvProjection) -> Result<usize> {
        self.projection_shapes(projection)?
            .iter()
            .try_fold(0usize, |sum, (_, shape)| {
                let size = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
                sum.checked_add(size)
            })
            .context("decoder parameter count overflow")
    }
}

pub struct RotaryDecoder {
    config: RotaryDecoderConfig,
    parameters: NamedParameters,
    projection: KvProjection,
}

impl RotaryDecoder {
    /// Seeded Xavier matrices and unit RMSNorm scales.
    pub fn new(config: RotaryDecoderConfig, seed: u64) -> Result<Self> {
        Self::new_grouped(config, config.heads, seed)
    }

    /// Use a single key/value projection for each contiguous group of query heads.
    pub fn new_grouped(config: RotaryDecoderConfig, kv_heads: usize, seed: u64) -> Result<Self> {
        Self::new_with_projection(config, KvProjection::Grouped(kv_heads), seed)
    }

    pub fn new_with_projection(
        config: RotaryDecoderConfig,
        projection: KvProjection,
        seed: u64,
    ) -> Result<Self> {
        config
            .projection_parameter_count(projection)?
            .checked_mul(size_of::<f32>())
            .context("parameter byte count overflow")?;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut parameters = NamedParameters::default();
        for (name, shape) in config.projection_shapes(projection)? {
            let values = if shape.len() == 1 {
                vec![1.; shape[0]]
            } else {
                let limit = (6. / (shape[0] + shape[1]) as f32).sqrt();
                (0..shape[0] * shape[1])
                    .map(|_| rng.random_range(-limit..limit))
                    .collect()
            };
            parameters.insert(name, values, shape, "train".into())?;
        }
        Ok(Self {
            config,
            parameters,
            projection,
        })
    }

    /// Bind an existing named archive without allocating a second set of weights.
    /// A shared vocabulary has exactly one entry, token.weight.
    pub fn from_parameters(
        config: RotaryDecoderConfig,
        parameters: NamedParameters,
    ) -> Result<Self> {
        Self::from_grouped_parameters(config, config.heads, parameters)
    }

    /// Bind a packed [Q, K, V] parameter archive with the specified number of KV heads.
    pub fn from_grouped_parameters(
        config: RotaryDecoderConfig,
        kv_heads: usize,
        parameters: NamedParameters,
    ) -> Result<Self> {
        Self::from_projected_parameters(config, KvProjection::Grouped(kv_heads), parameters)
    }

    pub fn from_projected_parameters(
        config: RotaryDecoderConfig,
        projection: KvProjection,
        parameters: NamedParameters,
    ) -> Result<Self> {
        let specs = config.projection_shapes(projection)?;
        ensure!(
            specs.len() == parameters.iter().count(),
            "unexpected number of decoder tensors"
        );
        for (name, shape) in specs {
            parameters.get(&name, &shape)?;
        }
        Ok(Self {
            config,
            parameters,
            projection,
        })
    }

    pub fn config(&self) -> RotaryDecoderConfig {
        self.config
    }

    pub fn kv_heads(&self) -> usize {
        match self.projection {
            KvProjection::Grouped(h) => h,
            KvProjection::Latent(_) => self.config.heads,
        }
    }

    pub fn projection(&self) -> KvProjection {
        self.projection
    }

    pub fn parameters(&self) -> &NamedParameters {
        &self.parameters
    }

    // The ordinary graph evaluates this mask once and shares it across layers.
    // Streaming attention proves the position comparison and skips the entire
    // expression. Only the two linear position vectors live on the host.
    /// Exact causal mask shared between attention layers.
    pub fn causal_mask(sequence: usize) -> Result<Tensor> {
        ensure!(
            sequence <= (1 << f32::MANTISSA_DIGITS) + 1,
            "causal positions must be exactly representable as f32"
        );
        let positions: Vec<f32> = (0..sequence).map(|i| i as f32).collect();
        let query = Tensor::constant(positions.clone(), vec![1, 1, sequence, 1]);
        let key = Tensor::constant(positions, vec![1, 1, 1, sequence]);
        Ok(Tensor::constant(vec![f32::NEG_INFINITY], vec![]).mask(key.gt(query)))
    }

    /// Map [batch, sequence] token IDs to [batch, sequence, vocab] FP32 logits.
    /// BF16 rounds matrix operands and outputs. Residuals, norms, rotations and softmax stay FP32.
    pub fn forward(&self, tokens: IndexTensor, precision: ValueDType) -> Result<Tensor> {
        self.forward_with_masks(tokens, precision, &[])
    }

    /// Supply one additive [1, 1, sequence, sequence] mask per logical layer,
    /// or an empty slice to reuse a global causal mask.
    pub fn forward_with_masks(
        &self,
        tokens: IndexTensor,
        precision: ValueDType,
        masks: &[Tensor],
    ) -> Result<Tensor> {
        self.qat_forward_with_masks(tokens, precision, masks, WeightPolicy::F32)
    }

    /// As [Self::forward_with_masks], with optional weight fake quantization
    /// on FP32 matrix rows before any transpose or BF16 cast. Gradients flow
    /// to the original FP32 parameters.
    pub fn qat_forward_with_masks(
        &self,
        tokens: IndexTensor,
        precision: ValueDType,
        masks: &[Tensor],
        policy: WeightPolicy,
    ) -> Result<Tensor> {
        self.forward_impl(tokens, precision, masks, policy, None)
    }

    /// As [Self::weighted_loss], using custom attention masks and projecting
    /// disjoint chunks of flattened positions. See [super::chunked_linear_cross_entropy].
    pub fn chunked_weighted_loss_with_masks(
        &self,
        tokens: IndexTensor,
        target_chunks: &[IndexTensor],
        weights: Tensor,
        precision: ValueDType,
        masks: &[Tensor],
    ) -> Result<Tensor> {
        self.qat_chunked_weighted_loss_with_masks(
            tokens,
            target_chunks,
            weights,
            precision,
            masks,
            WeightPolicy::F32,
        )
    }

    /// As [Self::chunked_weighted_loss_with_masks], with one fake-quantized
    /// embedding shared by token lookup and all classifier chunks.
    pub fn qat_chunked_weighted_loss_with_masks(
        &self,
        tokens: IndexTensor,
        target_chunks: &[IndexTensor],
        weights: Tensor,
        precision: ValueDType,
        masks: &[Tensor],
        policy: WeightPolicy,
    ) -> Result<Tensor> {
        ensure!(
            tokens.shape() == weights.shape(),
            "one weight required per token"
        );
        self.forward_impl(
            tokens,
            precision,
            masks,
            policy,
            Some((target_chunks, weights)),
        )
    }

    fn forward_impl(
        &self,
        tokens: IndexTensor,
        precision: ValueDType,
        masks: &[Tensor],
        policy: WeightPolicy,
        loss: Option<(&[IndexTensor], Tensor)>,
    ) -> Result<Tensor> {
        let c = self.config;
        let &[b, s] = tokens.shape().as_slice() else {
            anyhow::bail!("expected [batch, sequence] tokens")
        };
        ensure!(
            b > 0 && s > 0 && s <= c.max_sequence,
            "invalid decoder input shape [{b}, {s}]"
        );
        let (w, h, d) = (c.width, c.heads, c.head_width());
        let attention = h * d;
        let rows = b.checked_mul(s).context("row count overflow")?;
        let widest = h
            .checked_mul(s)
            .context("score width overflow")?
            .max(c.vocab)
            .max(3 * w)
            .max(c.hidden);
        rows.checked_mul(widest)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .context("decoder activation size overflow")?;
        // Share a single graph node across logical passes of a physical
        // parameter. Its value is recomputed from the master on each execution.
        let mut quantized = BTreeMap::<usize, Tensor>::new();
        let mut matrix = |name: &str, shape: &[usize]| -> Result<Tensor> {
            let parameter = self.parameters.get(name, shape)?;
            let format = policy.for_tensor(name, shape);
            if format == WeightFormat::F32 {
                return Ok(parameter.into());
            }
            let value = match quantized.entry(parameter.id()) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    entry.insert(Tensor::from(parameter).fake_quantize(format)?)
                }
            };
            Ok(value.clone())
        };
        let embedding = matrix("token.weight", &[c.vocab, w])?;
        let mut x = embedding.clone().embedding_indices(tokens);
        let rotary_width = match self.projection {
            KvProjection::Grouped(_) => d,
            KvProjection::Latent(_) => d / 2,
        };
        let rope = RotaryEmbedding::new(s, rotary_width, 0, c.theta)?;
        let order = c.layer_order()?;
        ensure!(
            masks.is_empty()
                || (masks.len() == order.len()
                    && masks
                        .iter()
                        .all(|mask| mask.shape().as_slice() == [1, 1, s, s])),
            "expected one square additive mask per logical layer"
        );
        let mask = masks
            .first()
            .cloned()
            .map_or_else(|| Self::causal_mask(s), Ok)?;
        let narrow = |x: Tensor| {
            if precision == ValueDType::BF16 {
                x.cast(ValueDType::BF16)
            } else {
                x
            }
        };
        let promote = |x: Tensor| {
            if precision == ValueDType::BF16 {
                x.cast(ValueDType::F32)
            } else {
                x
            }
        };
        let project = |x: Tensor, weight: Tensor| {
            let output = weight.shape()[0];
            narrow(x.reshape(vec![rows, weight.shape()[1]]))
                .matmul(narrow(weight.transpose()))
                .reshape(vec![b, s, output])
        };
        let norm = |x, name: &str| rms_norm(x, self.parameters.get(name, &[w])?, c.epsilon);
        for (depth, i) in order.into_iter().enumerate() {
            let mask = masks.get(depth).unwrap_or(&mask);
            let name = |part: &str| format!("layer.{i}.{part}.weight");
            let mut linear = |x, part: &str, input, output| -> Result<Tensor> {
                Ok(project(x, matrix(&name(part), &[output, input])?))
            };
            let a = norm(x.clone(), &name("attn_norm"))?;
            let (q, k, v) = match self.projection {
                KvProjection::Latent(rank) => latent::project(
                    a,
                    c,
                    rank,
                    &rope,
                    precision,
                    self.parameters.get(&name("mla_norm"), &[rank])?.into(),
                    &mut linear,
                )?,
                KvProjection::Grouped(kv) => {
                    let packed = linear(a, "qkv", w, attention + 2 * kv * d)?;
                    let split = |offset, heads| {
                        packed
                            .clone()
                            .narrow(2, offset, heads * d)
                            .reshape(vec![b, s, heads, d])
                            .permute(vec![0, 2, 1, 3])
                    };
                    // Rotate each shared key once. Keep grouping as a final view so
                    // streaming attention can read compact K/V and autodiff sums dK/dV.
                    let expand = |x: Tensor| {
                        if kv == h {
                            x
                        } else {
                            x.reshape(vec![b, kv, 1, s, d])
                                .broadcast(vec![b, kv, h / kv, s, d])
                                .reshape(vec![b, h, s, d])
                        }
                    };
                    let q = narrow(rope.apply(promote(split(0, h)))?);
                    let k = expand(narrow(rope.apply(promote(split(attention, kv)))?));
                    let v = expand(split(attention + kv * d, kv));
                    (q, k, v)
                }
            };
            let scores =
                promote(q.matmul(k.transpose())) * (d as f32).sqrt().recip() + mask.clone();
            let context = narrow(softmax(scores, 3))
                .matmul(v)
                .permute(vec![0, 2, 1, 3])
                .reshape(vec![b, s, attention]);
            x = x + promote(linear(context, "out", attention, w)?);
            let f = norm(x.clone(), &name("ffn_norm"))?;
            let gate = narrow(silu(promote(linear(f.clone(), "gate", w, c.hidden)?)));
            let up = linear(f, "up", w, c.hidden)?;
            x = x + promote(linear(gate * up, "down", c.hidden, w)?);
        }
        let hidden = norm(x, "final_norm.weight")?;
        match loss {
            Some((chunks, weights)) => super::chunked_linear_cross_entropy(
                hidden.reshape(vec![rows, w]),
                embedding,
                chunks,
                weights.reshape(vec![rows]),
                precision,
            ),
            None => Ok(promote(project(hidden, embedding))),
        }
    }

    /// Sum indexed cross entropy times per-target weights, all shaped [batch, sequence].
    /// Use zero for masked positions (which still need valid target IDs). To accumulate
    /// a mean across microbatches, divide each mask by the update's total target count.
    pub fn weighted_loss(
        &self,
        tokens: IndexTensor,
        targets: IndexTensor,
        weights: Tensor,
        precision: ValueDType,
    ) -> Result<Tensor> {
        ensure!(
            tokens.shape() == targets.shape() && tokens.shape() == weights.shape(),
            "target and weight shapes must match tokens"
        );
        let logits = self.forward(tokens, precision)?;
        let losses = logits.indexed_cross_entropy_indices(targets) * weights;
        let rows = losses.shape().iter().product();
        Ok(losses.reshape(vec![rows]).reduce_sum(0))
    }

    /// Mean cross entropy. Caller provides already shifted targets, with no padding.
    pub fn loss(
        &self,
        tokens: IndexTensor,
        targets: IndexTensor,
        precision: ValueDType,
    ) -> Result<Tensor> {
        ensure!(
            tokens.shape() == targets.shape(),
            "target shape must match tokens"
        );
        let logits = self.forward(tokens, precision)?;
        Ok(logits.indexed_cross_entropy_indices(targets).mean_all())
    }
}

#[cfg(test)]
mod tests;
