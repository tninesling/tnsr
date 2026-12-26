//! Policy and graph construction for the language-model experiments.
//! The default configuration serializes identically to the original dense decoder.
mod binding;
pub use binding::{ModelSpec, WeightBinding};
mod activation;
pub use activation::ActivationPolicy;
mod checkpoint;
mod objective;
pub use objective::LossLayout;
mod preset;
pub use preset::{DecoderOverrides, Preset};

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use tnsr_core::{
    parameters::NamedParameters,
    quantization::WeightPolicy,
    tensor::{IndexTensor, TensorExpr, ValueDType},
};
use tnsr_nn::{KvProjection, RotaryDecoder as Base, RotaryDecoderConfig};
type Tensor = TensorExpr<f32>;

/// Local windows include the current position. Global layers are counted
/// from one, including repeated passes through the same physical weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::Args)]
#[serde(deny_unknown_fields)]
pub struct Attention {
    /// Local causal window, in tokens. Omit for full causal attention.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<usize>,
    /// Make every Nth logical layer global.
    #[arg(long, requires = "window")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_every: Option<usize>,
    /// KV heads shared by contiguous groups of query heads.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_heads: Option<usize>,
    /// Project content keys and values through one shared latent of this width.
    #[arg(long, conflicts_with = "kv_heads")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mla_rank: Option<usize>,
}

impl Attention {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ModelConfig {
    #[serde(flatten)]
    pub base: RotaryDecoderConfig,
    #[serde(default, skip_serializing_if = "Attention::is_default")]
    pub attention: Attention,
}

impl From<RotaryDecoderConfig> for ModelConfig {
    fn from(base: RotaryDecoderConfig) -> Self {
        Self {
            base,
            attention: Attention::default(),
        }
    }
}

impl std::ops::Deref for ModelConfig {
    type Target = RotaryDecoderConfig;
    fn deref(&self) -> &Self::Target {
        &self.base
    }
}

impl ModelConfig {
    pub fn checkpoint_version(self) -> u32 {
        if !self.attention.is_default() {
            3
        } else if self.layer_loop.is_some() {
            2
        } else {
            1
        }
    }
    pub fn kv_heads(self) -> usize {
        self.attention.kv_heads.unwrap_or(self.heads)
    }

    fn projection(self) -> KvProjection {
        self.attention
            .mla_rank
            .map_or(KvProjection::Grouped(self.kv_heads()), KvProjection::Latent)
    }

    pub fn parameter_count(self) -> Result<usize> {
        ensure!(self.attention.window != Some(0), "window must be positive");
        if let Some(interval) = self.attention.global_every {
            ensure!(
                interval > 0 && self.attention.window.is_some(),
                "global interval requires a local window and a positive period"
            );
        }
        ensure!(
            self.attention.mla_rank.is_none() || self.attention.kv_heads.is_none(),
            "MLA and grouped KV projections are mutually exclusive"
        );
        self.base.projection_parameter_count(self.projection())
    }

    pub fn windows(self) -> Result<Vec<Option<usize>>> {
        self.parameter_count()?;
        let depth = self.effective_layers()?;
        let mut windows = Vec::new();
        windows.try_reserve_exact(depth)?;
        for index in 1..=depth {
            let global = self
                .attention
                .global_every
                .is_some_and(|n| index.is_multiple_of(n));
            windows.push(if global { None } else { self.attention.window });
        }
        Ok(windows)
    }

    /// Logical K/V payload only, excluding workspace, logits and allocator slack.
    /// For MLA this estimates a compressed decode cache. The training
    /// graph expands the latent into full K/V before attention.
    pub fn kv_elements(self, sequence: usize) -> Result<usize> {
        ensure!(
            (1..=self.max_sequence).contains(&sequence),
            "invalid context"
        );
        let positions = self.windows()?.iter().try_fold(0usize, |sum, w| {
            sum.checked_add(sequence.min(w.unwrap_or(sequence)))
                .ok_or_else(|| anyhow::anyhow!("KV capacity overflow"))
        })?;
        if let Some(rank) = self.attention.mla_rank {
            return positions
                .checked_mul(rank + self.head_width() / 2)
                .ok_or_else(|| anyhow::anyhow!("KV capacity overflow"));
        }
        positions
            .checked_mul(self.head_width())
            .and_then(|n| n.checked_mul(self.kv_heads()))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("KV capacity overflow"))
    }

    fn masks(self, sequence: usize) -> Result<Vec<Tensor>> {
        ensure!(
            (1..=self.max_sequence).contains(&sequence),
            "invalid context"
        );
        let Some(window) = self.attention.window.filter(|&w| w < sequence) else {
            return Ok(Vec::new());
        };
        let full = Base::causal_mask(sequence)?;
        let last = sequence - 1 + (window - 1);
        ensure!(
            last <= (1 << f32::MANTISSA_DIGITS),
            "window positions lose precision"
        );
        // Match the streaming planner's two position comparisons. The host
        // stores O(sequence) coordinates, never a square table of mask values.
        let query = Tensor::constant(
            (0..sequence).map(|i| i as f32).collect(),
            vec![1, 1, sequence, 1],
        );
        let end = Tensor::constant(
            (0..sequence).map(|j| (j + window - 1) as f32).collect(),
            vec![1, 1, 1, sequence],
        );
        let local =
            full.clone() + Tensor::constant(vec![f32::NEG_INFINITY], vec![]).mask(query.gt(end));
        Ok(self
            .windows()?
            .into_iter()
            .map(|w| {
                if w.is_some() {
                    local.clone()
                } else {
                    full.clone()
                }
            })
            .collect())
    }
}

pub struct Decoder {
    model: Base,
    config: ModelConfig,
}

impl Decoder {
    pub fn new(config: impl Into<ModelConfig>, seed: u64) -> Result<Self> {
        let config = config.into();
        config.parameter_count()?;
        Ok(Self {
            model: Base::new_with_projection(config.base, config.projection(), seed)?,
            config,
        })
    }

    pub fn from_parameters(config: ModelConfig, params: NamedParameters) -> Result<Self> {
        config.parameter_count()?;
        Ok(Self {
            model: Base::from_projected_parameters(config.base, config.projection(), params)?,
            config,
        })
    }

    pub fn config(&self) -> ModelConfig {
        self.config
    }
    /// Underlying decoder for inference adapters. Pass config().windows()
    /// alongside it to preserve the training attention policy.
    pub fn rotary(&self) -> &Base {
        &self.model
    }

    pub fn parameters(&self) -> &NamedParameters {
        self.model.parameters()
    }

    /// Hidden projection matrices for Muon, once per physical parameter.
    ///
    /// Packed QKV stays together, even under grouped-query attention. The tied
    /// vocabulary and all normalization vectors stay on the fallback optimizer.
    pub fn muon_parameter_ids(&self) -> Vec<usize> {
        self.parameters()
            .iter()
            .filter(|(name, p)| name.starts_with("layer.") && p.parameter.shape().len() == 2)
            .map(|(_, p)| p.parameter.id())
            .collect()
    }

    pub fn forward(&self, tokens: IndexTensor, precision: ValueDType) -> Result<Tensor> {
        self.qat_forward(tokens, precision, WeightPolicy::F32)
    }

    /// Build CPU logits with quantization-aware training (QAT) for the selected
    /// weights. The embedding and output projection share a single matrix.
    /// The policy applies to FP32 masters before the optional BF16 casts.
    pub fn qat_forward(
        &self,
        tokens: IndexTensor,
        precision: ValueDType,
        policy: WeightPolicy,
    ) -> Result<Tensor> {
        let &[_, sequence] = tokens.shape().as_slice() else {
            anyhow::bail!("expected [batch, sequence] tokens")
        };
        let masks = self.config.masks(sequence)?;
        self.model
            .qat_forward_with_masks(tokens, precision, &masks, policy)
    }

    /// Weighted loss with exact rank-one target feeds in flattened token
    /// order. Apply [ActivationPolicy::apply_with_logits] after differentiation
    /// to release each chunk's logits before backward. This composes with
    /// block or FFN replay in the same checkpoint pass. The loss uses the
    /// same decoder weights and attention masks as
    /// [Self::weighted_loss]. Check device parity and memory before deployment.
    pub fn chunked_weighted_loss(
        &self,
        tokens: IndexTensor,
        target_chunks: &[IndexTensor],
        weights: Tensor,
        precision: ValueDType,
    ) -> Result<Tensor> {
        self.qat_chunked_weighted_loss(tokens, target_chunks, weights, precision, WeightPolicy::F32)
    }

    /// Chunked version of [Self::qat_weighted_loss]. All chunks use the same
    /// classifier as [Self::qat_forward]. See [Self::chunked_weighted_loss]
    /// for target order and activation checkpointing.
    pub fn qat_chunked_weighted_loss(
        &self,
        tokens: IndexTensor,
        target_chunks: &[IndexTensor],
        weights: Tensor,
        precision: ValueDType,
        policy: WeightPolicy,
    ) -> Result<Tensor> {
        let &[_, sequence] = tokens.shape().as_slice() else {
            anyhow::bail!("expected [batch, sequence] tokens")
        };
        self.model.qat_chunked_weighted_loss_with_masks(
            tokens,
            target_chunks,
            weights,
            precision,
            &self.config.masks(sequence)?,
            policy,
        )
    }

    pub fn weighted_loss(
        &self,
        tokens: IndexTensor,
        targets: IndexTensor,
        weights: Tensor,
        precision: ValueDType,
    ) -> Result<Tensor> {
        self.qat_weighted_loss(tokens, targets, weights, precision, WeightPolicy::F32)
    }

    /// Sum weighted token losses using [Self::qat_forward]. Straight-through
    /// gradients update the original FP32 parameters, including tied weights.
    pub fn qat_weighted_loss(
        &self,
        tokens: IndexTensor,
        targets: IndexTensor,
        weights: Tensor,
        precision: ValueDType,
        policy: WeightPolicy,
    ) -> Result<Tensor> {
        ensure!(
            tokens.shape() == targets.shape() && tokens.shape() == weights.shape(),
            "target and weight shapes must match tokens"
        );
        let losses = self
            .qat_forward(tokens, precision, policy)?
            .indexed_cross_entropy_indices(targets)
            * weights;
        let rows = losses.shape().iter().product();
        Ok(losses.reshape(vec![rows]).reduce_sum(0))
    }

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
        Ok(self
            .forward(tokens, precision)?
            .indexed_cross_entropy_indices(targets)
            .mean_all())
    }
}

#[cfg(test)]
mod tests;
