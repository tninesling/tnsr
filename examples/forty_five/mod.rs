//! Explicit forty-five actor/critic model assembled from tnsr primitives.
pub mod ppo;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use tnsr::nn;
use tnsr::parameters::NamedParameters;
use tnsr::tensor::{IndexInputs, IndexTensor, Parameter, Shape, TensorExpr, ValueDType};
use tnsr::{Runtime, SimpleExecutor};
use tnsr_io::{Bundle, Snapshot};

pub fn runtime(backend: &str) -> Result<Runtime<f32>> {
    match backend {
        "cpu" => Ok(Runtime::Cpu(SimpleExecutor::new())),
        #[cfg(feature = "cuda")]
        "cuda" => {
            let mut executor = tnsr::ptx::PtxExecutor::try_new()?;
            executor.set_matmul_precision(tnsr::tile::MatMulPrecision::StrictF32);
            Ok(Runtime::Ptx(executor))
        }
        _ => bail!("unsupported backend {backend}; compile with --features cuda for GPU execution"),
    }
}

type Tensor = TensorExpr<f32>;
type Specs = BTreeMap<String, (Shape, &'static str)>;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub token_dim: usize,
    pub token_heads: usize,
    pub token_layers: usize,
    pub token_max_tokens: usize,
    pub token_vocab_size: usize,
    pub token_type_vocab_size: usize,
    pub phase_embed_dim: usize,
    pub num_phases: usize,
    pub use_phase_heads: bool,
    pub use_card_conditioned_actions: bool,
    /// Optional training-only probability head on the shared value features.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub use_match_value: bool,
    /// Frozen dealer-team probabilities on the 59 × 59 exact-score grid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_prior: Option<Vec<f32>>,
    pub use_separate_critic: bool,
    pub use_privileged_critic: bool,
    pub use_rope: bool,
    pub use_swiglu: bool,
}
pub struct Model {
    pub config: Config,
    pub parameters: NamedParameters,
    mixed_bf16: bool,
    packed_ffn_rows: Option<usize>,
}
fn linear_specs(specs: &mut Specs, prefix: &str, input: usize, output: usize, group: &'static str) {
    specs.insert(format!("{prefix}.weight"), (vec![output, input], group));
    specs.insert(format!("{prefix}.bias"), (vec![output], group));
}
fn norm_specs(specs: &mut Specs, prefix: &str, width: usize, group: &'static str) {
    specs.insert(format!("{prefix}.weight"), (vec![width], group));
    specs.insert(format!("{prefix}.bias"), (vec![width], group));
}
impl Model {
    pub fn load(directory: &Path) -> Result<Self> {
        Self::from_bundle(&ppo::checkpoint::read(directory)?)
    }
    pub fn weights(&self) -> Result<Bundle> {
        self.validate()?;
        Ok(Bundle {
            application: ppo::checkpoint::APPLICATION.into(),
            model: Snapshot::capture(&self.parameters)?,
            config: serde_json::to_value(&self.config)?,
            optimizer: None,
            state: None,
        })
    }
    fn from_bundle(bundle: &Bundle) -> Result<Self> {
        ensure!(
            bundle.application == ppo::checkpoint::APPLICATION
                && bundle.model.layout.aliases.is_empty(),
            "unexpected PPO application or tied tensors"
        );
        let model = Self {
            parameters: bundle.model.load_weights()?,
            mixed_bf16: false,
            packed_ffn_rows: None,
            config: serde_json::from_value(bundle.config.clone())?,
        };
        model.validate()?;
        Ok(model)
    }
    pub fn validate(&self) -> Result<()> {
        let c = &self.config;
        if let Some(table) = &c.match_prior {
            ensure!(
                c.use_match_value
                    && c.token_vocab_size == 638
                    && c.token_max_tokens >= 6
                    && table.len() == 59 * 59
                    && table.iter().all(|&p| p > 0. && p < 1.),
                "match prior requires exact scores, a match head and 59x59 interior probabilities"
            );
        }
        ensure!(
            c.use_swiglu && !c.use_rope && !c.use_privileged_critic,
            "this port supports learned-position SwiGLU encoders and legal-information critics"
        );
        ensure!(
            c.token_dim >= 2
                && c.token_dim <= 4096
                && c.token_heads > 0
                && c.token_dim.is_multiple_of(c.token_heads),
            "invalid model width/heads"
        );
        ensure!(
            c.token_layers > 0
                && c.token_layers <= 128
                && c.token_max_tokens > 0
                && c.token_max_tokens <= 8192,
            "invalid model layers/sequence"
        );
        ensure!(
            !c.use_card_conditioned_actions || (c.use_phase_heads && c.token_max_tokens >= 15),
            "card heads require phase heads and 15 token positions"
        );
        ensure!(
            c.phase_embed_dim > 0 && c.phase_embed_dim <= 4096 && c.num_phases > 0,
            "invalid phase embedding"
        );
        ensure!(
            c.token_vocab_size > 0
                && c.token_vocab_size <= 1 << 24
                && c.token_type_vocab_size > 0
                && c.token_type_vocab_size <= 1 << 24
                && c.num_phases <= 1 << 24,
            "invalid embedding vocabulary"
        );
        let specs = self.specs();
        self.parameters
            .validate_names(&specs.keys().cloned().collect::<HashSet<_>>())?;
        for (name, (shape, group)) in &specs {
            self.parameters.get(name, shape)?;
            let actual = self
                .parameters
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, entry)| entry.group.as_str());
            ensure!(actual == Some(*group), "{name}: wrong optimizer group");
        }
        Ok(())
    }
    fn specs(&self) -> Specs {
        let c = &self.config;
        let d = c.token_dim;
        let phase = c.phase_embed_dim;
        let hidden = (8 * d).div_ceil(3);
        let mut specs = Specs::new();
        specs.insert(
            "phase_embedding.weight".into(),
            (vec![c.num_phases, phase], "policy"),
        );
        for (prefix, group) in [("token_encoder", "policy"), ("critic_encoder", "value")] {
            if prefix == "critic_encoder" && !c.use_separate_critic {
                continue;
            }
            for (name, rows) in [
                ("token_embedding", c.token_vocab_size),
                ("token_type_embedding", c.token_type_vocab_size),
                ("position_embedding", c.token_max_tokens),
            ] {
                specs.insert(format!("{prefix}.{name}.weight"), (vec![rows, d], group));
            }
            for layer in 0..c.token_layers {
                let p = format!("{prefix}.encoder.layers.{layer}");
                norm_specs(&mut specs, &format!("{p}.attn_norm"), d, group);
                norm_specs(&mut specs, &format!("{p}.ffn_norm"), d, group);
                linear_specs(
                    &mut specs,
                    &format!("{p}.attention.qkv_proj"),
                    d,
                    3 * d,
                    group,
                );
                linear_specs(&mut specs, &format!("{p}.attention.out_proj"), d, d, group);
                for projection in ["gate_proj", "up_proj"] {
                    linear_specs(
                        &mut specs,
                        &format!("{p}.feed_forward.{projection}"),
                        d,
                        hidden,
                        group,
                    );
                }
                linear_specs(
                    &mut specs,
                    &format!("{p}.feed_forward.down_proj"),
                    hidden,
                    d,
                    group,
                );
            }
            norm_specs(&mut specs, &format!("{prefix}.output_norm"), d, group);
        }
        for (prefix, query, group) in [
            ("policy_pool", d + phase, "policy"),
            ("value_pool.pool", d, "value"),
        ] {
            norm_specs(&mut specs, &format!("{prefix}.query_norm"), query, group);
            linear_specs(&mut specs, &format!("{prefix}.query_proj"), query, d, group);
            for name in ["key_proj", "value_proj"] {
                linear_specs(&mut specs, &format!("{prefix}.{name}"), d, d, group);
            }
        }
        specs.insert("value_pool.query".into(), (vec![d], "value"));
        norm_specs(&mut specs, "policy_trunk.0", 2 * d + phase, "policy");
        linear_specs(&mut specs, "policy_trunk.1", 2 * d + phase, d, "policy");
        norm_specs(&mut specs, "policy_trunk.3", d, "policy");
        norm_specs(&mut specs, "value_trunk.0", 2 * d, "value");
        for (name, input, output) in [
            ("value_trunk.1", 2 * d, d),
            ("value_trunk.3", d, d / 2),
            ("value_trunk.5", d / 2, 1),
        ] {
            linear_specs(&mut specs, name, input, output, "value");
        }
        if c.use_match_value {
            linear_specs(&mut specs, "match_value", d / 2, 1, "value");
        }
        if c.use_phase_heads {
            linear_specs(&mut specs, "bid_head", d, 5, "policy");
            linear_specs(&mut specs, "suit_head", d, 4, "policy");
            if c.use_card_conditioned_actions {
                for name in ["play_query", "play_keys", "discard_cards"] {
                    linear_specs(
                        &mut specs,
                        &format!("card_action_heads.{name}"),
                        d,
                        d,
                        "policy",
                    );
                }
                linear_specs(&mut specs, "card_action_heads.play_bias", d, 1, "policy");
                specs.insert(
                    "card_action_heads.discard_count_embedding.weight".into(),
                    (vec![6, d], "policy"),
                );
                norm_specs(
                    &mut specs,
                    "card_action_heads.discard_trunk.0",
                    3 * d,
                    "policy",
                );
                linear_specs(
                    &mut specs,
                    "card_action_heads.discard_trunk.1",
                    3 * d,
                    d,
                    "policy",
                );
                linear_specs(
                    &mut specs,
                    "card_action_heads.discard_trunk.3",
                    d,
                    1,
                    "policy",
                );
            } else {
                linear_specs(&mut specs, "discard_head", d, 32, "policy");
                linear_specs(&mut specs, "play_head", d, 5, "policy");
            }
        } else {
            linear_specs(&mut specs, "policy_head", d, 46, "policy");
        }
        specs
    }
    fn p(&self, name: &str, shape: &[usize]) -> Result<Parameter<f32>> {
        self.parameters.get(name, shape)
    }
    fn linear(&self, prefix: &str, x: Tensor, input: usize, output: usize) -> Result<Tensor> {
        let mut shape = x.shape().to_vec();
        ensure!(
            shape.last() == Some(&input),
            "linear input feature width disagrees with its weights"
        );
        // A shared dense weight contracts over all leading rows in its gradient.
        // Flatten before matmul to avoid per-example weight-gradient matrices
        // followed by a separate batch reduction. Restore the external shape;
        // gradient summation grouping may differ, so retain the PPO parity gates.
        let flatten = shape.len() > 2;
        let x = if flatten {
            let rows = shape[..shape.len() - 1]
                .iter()
                .try_fold(1usize, |rows, extent| rows.checked_mul(*extent))
                .context("linear row count overflows usize")?;
            x.reshape(vec![rows, input])
        } else {
            x
        };
        let weight =
            Tensor::from(self.p(&format!("{prefix}.weight"), &[output, input])?).transpose();
        let bias = self.p(&format!("{prefix}.bias"), &[output])?;
        let result = if self.mixed_bf16 {
            x.linear_bf16(weight, bias.into())?
        } else {
            nn::linear(x, weight, Some(bias))
        };
        if flatten {
            *shape
                .last_mut()
                .context("linear input has no feature dimension")? = output;
            Ok(result.reshape(shape))
        } else {
            Ok(result)
        }
    }
    fn norm(&self, prefix: &str, x: Tensor, width: usize) -> Result<Tensor> {
        let x = if self.mixed_bf16 {
            x.cast(ValueDType::F32)
        } else {
            x
        };
        let axis = x.shape().len() - 1;
        Ok(nn::layer_norm(
            x,
            axis,
            self.p(&format!("{prefix}.weight"), &[width])?,
            self.p(&format!("{prefix}.bias"), &[width])?,
            1e-5,
        ))
    }
    fn silu(&self, x: Tensor) -> Tensor {
        if self.mixed_bf16 {
            nn::silu(x.cast(ValueDType::F32)).cast(ValueDType::BF16)
        } else {
            nn::silu(x)
        }
    }
    fn gelu(&self, x: Tensor) -> Tensor {
        if self.mixed_bf16 {
            nn::gelu(x.cast(ValueDType::F32)).cast(ValueDType::BF16)
        } else {
            nn::gelu(x)
        }
    }
    fn sum_f32(&self, x: Tensor, axis: usize) -> Tensor {
        (if self.mixed_bf16 {
            x.cast(ValueDType::F32)
        } else {
            x
        })
        .reduce_sum(axis)
    }
    pub fn forward_mixed(&self, batch: usize) -> Result<(Tensor, Tensor)> {
        Self {
            config: self.config.clone(),
            parameters: self.parameters.clone(),
            mixed_bf16: true,
            packed_ffn_rows: None,
        }
        .forward(batch)
    }
    /// Experimental tokenwise FFN packing; attention keeps its original layout.
    /// The caller supplies matching `ffn_rows` and `ffn_restore` integer feeds.
    pub fn forward_packed_ffn(&self, batch: usize, rows: usize) -> Result<(Tensor, Tensor)> {
        ensure!(
            rows > 0 && rows <= batch * self.config.token_max_tokens,
            "packed FFN row count is outside the dense domain"
        );
        Self {
            config: self.config.clone(),
            parameters: self.parameters.clone(),
            mixed_bf16: false,
            packed_ffn_rows: Some(rows),
        }
        .forward(batch)
    }
    fn encode(&self, prefix: &str, batch: usize) -> Result<Tensor> {
        let c = &self.config;
        let d = c.token_dim;
        let s = c.token_max_tokens;
        let heads = c.token_heads;
        let head = d / heads;
        let hidden = (8 * d).div_ceil(3);
        let tokens = IndexTensor::input("tokens", vec![batch, s]);
        let types = IndexTensor::input("token_types", vec![batch, s]);
        let mut positions: Vec<u32> = (0..s)
            .map(u32::try_from)
            .collect::<std::result::Result<_, _>>()?;
        if c.use_card_conditioned_actions {
            positions[10..15].fill(10);
        }
        let positions = IndexTensor::constant(positions, vec![1, s])?;
        let mut x = Tensor::from(self.p(
            &format!("{prefix}.token_embedding.weight"),
            &[c.token_vocab_size, d],
        )?)
        .embedding_indices(tokens)
            + Tensor::from(self.p(
                &format!("{prefix}.token_type_embedding.weight"),
                &[c.token_type_vocab_size, d],
            )?)
            .embedding_indices(types)
            + Tensor::from(self.p(&format!("{prefix}.position_embedding.weight"), &[s, d])?)
                .embedding_indices(positions);
        x = x.mask(Tensor::input("initial_mask", vec![batch, s, 1]));
        let key_mask = Tensor::input("key_mask", vec![batch, 1, 1, s]);
        for i in 0..c.token_layers {
            let p = format!("{prefix}.encoder.layers.{i}");
            let normalized = self.norm(&format!("{p}.attn_norm"), x.clone(), d)?;
            let qkv = self.linear(&format!("{p}.attention.qkv_proj"), normalized, d, 3 * d)?;
            let split = |start| {
                qkv.clone()
                    .narrow(2, start, d)
                    .reshape(vec![batch, s, heads, head])
                    .permute(vec![0, 2, 1, 3])
            };
            let (query, key, value) = (split(0), split(d), split(2 * d));
            let qk = query.matmul(key.transpose());
            let scores = if self.mixed_bf16 {
                let scaled = (qk.cast(ValueDType::F32) * (head as f32).sqrt().recip())
                    .cast(ValueDType::BF16);
                (scaled.cast(ValueDType::F32) + key_mask.clone())
                    .cast(ValueDType::BF16)
                    .cast(ValueDType::F32)
            } else {
                qk * (head as f32).sqrt().recip() + key_mask.clone()
            };
            let weights = nn::softmax(scores, 3);
            let weights = if self.mixed_bf16 {
                weights.cast(ValueDType::BF16)
            } else {
                weights
            };
            let context = weights
                .matmul(value)
                .permute(vec![0, 2, 1, 3])
                .reshape(vec![batch, s, d]);
            x = x + self.linear(&format!("{p}.attention.out_proj"), context, d, d)?;
            let ffn_input = if let Some(rows) = self.packed_ffn_rows {
                x.clone()
                    .reshape(vec![batch * s, d])
                    .embedding_indices(IndexTensor::input("ffn_rows", vec![rows]))
            } else {
                x.clone()
            };
            let normalized = self.norm(&format!("{p}.ffn_norm"), ffn_input, d)?;
            let gate = self.silu(self.linear(
                &format!("{p}.feed_forward.gate_proj"),
                normalized.clone(),
                d,
                hidden,
            )?);
            let up = self.linear(&format!("{p}.feed_forward.up_proj"), normalized, d, hidden)?;
            let update =
                self.linear(&format!("{p}.feed_forward.down_proj"), gate * up, hidden, d)?;
            let update = if let Some(rows) = self.packed_ffn_rows {
                let dense_rows = batch * s;
                // Each discarded row has its own constant-zero slot, avoiding
                // a many-to-one atomic gradient accumulation into a sentinel.
                let table = if rows < dense_rows {
                    Tensor::concat(
                        &[
                            update,
                            Tensor::constant(
                                vec![0.; (dense_rows - rows) * d],
                                vec![dense_rows - rows, d],
                            ),
                        ],
                        0,
                    )
                } else {
                    update
                };
                table
                    .embedding_indices(IndexTensor::input("ffn_restore", vec![dense_rows]))
                    .reshape(vec![batch, s, d])
            } else {
                update
            };
            x = x + update;
        }
        self.norm(&format!("{prefix}.output_norm"), x, d)
    }
    fn pool(
        &self,
        prefix: &str,
        encoded: Tensor,
        query: Tensor,
        query_width: usize,
        batch: usize,
    ) -> Result<Tensor> {
        let d = self.config.token_dim;
        let s = self.config.token_max_tokens;
        let query = self.norm(&format!("{prefix}.query_norm"), query, query_width)?;
        let query = self
            .linear(&format!("{prefix}.query_proj"), query, query_width, d)?
            .reshape(vec![batch, 1, d]);
        let keys = self.linear(&format!("{prefix}.key_proj"), encoded.clone(), d, d)?;
        let values = self.linear(&format!("{prefix}.value_proj"), encoded, d, d)?;
        let scores = self.sum_f32(query * keys, 2).reshape(vec![batch, s])
            * (d as f32).sqrt().recip()
            + Tensor::input("pool_mask", vec![batch, s]);
        let weights = nn::softmax(scores, 1).reshape(vec![batch, s, 1]);
        Ok((weights * values).reduce_sum(1).reshape(vec![batch, d]))
    }
    pub fn forward(&self, batch: usize) -> Result<(Tensor, Tensor)> {
        ensure!(batch > 0, "empty model batch");
        let c = &self.config;
        let d = c.token_dim;
        let phase = c.phase_embed_dim;
        let encoded = self.encode("token_encoder", batch)?;
        let cls = encoded.clone().narrow(1, 0, 1).reshape(vec![batch, d]);
        let phase_embedding =
            Tensor::from(self.p("phase_embedding.weight", &[c.num_phases, phase])?)
                .embedding_indices(IndexTensor::input("phases", vec![batch]));
        let query = Tensor::concat(&[cls.clone(), phase_embedding.clone()], 1);
        let pool = self.pool("policy_pool", encoded.clone(), query, d + phase, batch)?;
        let features = Tensor::concat(&[cls, pool, phase_embedding], 1);
        let features = self.norm("policy_trunk.0", features, 2 * d + phase)?;
        let features = self.gelu(self.linear("policy_trunk.1", features, 2 * d + phase, d)?);
        let policy = self.norm("policy_trunk.3", features, d)?;
        let logits = if c.use_phase_heads {
            let (discard, play) = if c.use_card_conditioned_actions {
                self.card_heads(policy.clone(), encoded.clone(), batch)?
            } else {
                (
                    self.linear("discard_head", policy.clone(), d, 32)?,
                    self.linear("play_head", policy.clone(), d, 5)?,
                )
            };
            Tensor::concat(
                &[
                    self.linear("bid_head", policy.clone(), d, 5)?,
                    self.linear("suit_head", policy, d, 4)?,
                    discard,
                    play,
                ],
                1,
            )
        } else {
            self.linear("policy_head", policy, d, 46)?
        };
        let value_encoded = if c.use_separate_critic {
            self.encode("critic_encoder", batch)?
        } else {
            encoded
        };
        let value_cls = value_encoded
            .clone()
            .narrow(1, 0, 1)
            .reshape(vec![batch, d]);
        let query = Tensor::from(self.p("value_pool.query", &[d])?)
            .reshape(vec![1, d])
            .broadcast(vec![batch, d]);
        let pool = self.pool("value_pool.pool", value_encoded, query, d, batch)?;
        let features = self.norm(
            "value_trunk.0",
            Tensor::concat(&[value_cls, pool], 1),
            2 * d,
        )?;
        let features = self.gelu(self.linear("value_trunk.1", features, 2 * d, d)?);
        let features = self.gelu(self.linear("value_trunk.3", features, d, d / 2)?);
        let logits = if self.mixed_bf16 {
            logits.cast(ValueDType::F32)
        } else {
            logits
        };
        let hand = self.linear("value_trunk.5", features.clone(), d / 2, 1)?;
        let values = if c.use_match_value {
            let score = self.linear("match_value", features, d / 2, 1)?;
            let score = if c.match_prior.is_some() {
                score + Tensor::input("match_log_odds", vec![batch, 1])
            } else {
                score
            };
            Tensor::concat(&[hand, nn::sigmoid(score)], 1)
        } else {
            hand
        };
        Ok((logits, values))
    }
    fn card_heads(
        &self,
        policy: Tensor,
        encoded: Tensor,
        batch: usize,
    ) -> Result<(Tensor, Tensor)> {
        let d = self.config.token_dim;
        let hand = encoded.narrow(1, 10, 5);
        let query = self
            .linear("card_action_heads.play_query", policy.clone(), d, d)?
            .reshape(vec![batch, 1, d]);
        let keys = self.linear("card_action_heads.play_keys", hand.clone(), d, d)?;
        let bias = self
            .linear("card_action_heads.play_bias", hand.clone(), d, 1)?
            .reshape(vec![batch, 5]);
        let play = self.sum_f32(query * keys, 2).reshape(vec![batch, 5])
            * (d as f32).sqrt().recip()
            + bias;
        let cards = self.linear("card_action_heads.discard_cards", hand, d, d)?;
        let membership: Vec<f32> = (0u8..32)
            .flat_map(|subset| (0..5).map(move |slot| f32::from((subset >> slot) & 1)))
            .collect();
        let counts: Vec<u32> = (0u8..32).map(u8::count_ones).collect();
        let scales: Vec<f32> = counts.iter().map(|&n| (n.max(1) as f32).sqrt()).collect();
        let membership = Tensor::constant(membership, vec![1, 32, 5]);
        let scales = Tensor::constant(scales, vec![1, 32, 1]);
        let (membership, scales) = if self.mixed_bf16 {
            (
                membership.cast(ValueDType::BF16),
                scales.cast(ValueDType::BF16),
            )
        } else {
            (membership, scales)
        };
        let subset = membership.matmul(cards) / scales;
        let count_embeddings =
            Tensor::from(self.p("card_action_heads.discard_count_embedding.weight", &[6, d])?)
                .embedding_indices(IndexTensor::constant(counts, vec![32])?)
                .reshape(vec![1, 32, d])
                .broadcast(vec![batch, 32, d]);
        let query = policy
            .reshape(vec![batch, 1, d])
            .broadcast(vec![batch, 32, d]);
        let features = Tensor::concat(&[subset, count_embeddings, query], 2);
        let features = self.norm("card_action_heads.discard_trunk.0", features, 3 * d)?;
        let features =
            self.gelu(self.linear("card_action_heads.discard_trunk.1", features, 3 * d, d)?);
        let discard = self
            .linear("card_action_heads.discard_trunk.3", features, d, 1)?
            .reshape(vec![batch, 32]);
        Ok((discard, play))
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Observations {
    pub token_ids: Vec<Vec<u32>>,
    pub token_type_ids: Vec<Vec<u32>>,
    pub phase_ids: Vec<u32>,
}
pub struct Inputs {
    pub floats: std::collections::HashMap<String, Vec<f32>>,
    pub indices: IndexInputs,
}

impl Observations {
    /// Keep every key-eligible row and every directly observed query row.
    /// This is specific to the model's current CLS/pooling/card consumers.
    pub fn packed_ffn_indices(&self, c: &Config) -> Result<(Vec<u32>, Vec<u32>)> {
        let dense_rows = self
            .token_ids
            .len()
            .checked_mul(c.token_max_tokens)
            .context("packed FFN dense row count overflows")?;
        ensure!(
            dense_rows > 0,
            "packed FFN requires a nonempty observation batch"
        );
        let mut keep = Vec::with_capacity(dense_rows);
        for ids in &self.token_ids {
            ensure!(
                ids.len() == c.token_max_tokens,
                "packed FFN token width mismatch"
            );
            for (position, &id) in ids.iter().enumerate() {
                keep.push(
                    id != 0
                        || position == 0
                        || (c.use_card_conditioned_actions && (10..15).contains(&position)),
                );
            }
        }
        // Fixed capacities limit graph variants; fillers are distinct original
        // rows rather than duplicate indices, so gather gradients stay injective.
        let live = keep.iter().filter(|&&value| value).count();
        let quantum = if dense_rows <= 512 { 32 } else { 128 };
        let capacity = live
            .div_ceil(quantum)
            .saturating_mul(quantum)
            .min(dense_rows);
        let mut fillers = capacity - live;
        for selected in &mut keep {
            if !*selected && fillers > 0 {
                *selected = true;
                fillers -= 1;
            }
        }
        let mut rows = Vec::with_capacity(capacity);
        let mut restore = vec![0; dense_rows];
        let mut omitted = capacity;
        for (row, selected) in keep.into_iter().enumerate() {
            if selected {
                restore[row] = u32::try_from(rows.len()).context("packed FFN index exceeds u32")?;
                rows.push(u32::try_from(row).context("packed FFN row exceeds u32")?);
            } else {
                restore[row] =
                    u32::try_from(omitted).context("packed FFN inverse index exceeds u32")?;
                omitted += 1;
            }
        }
        Ok((rows, restore))
    }
    pub fn inputs(&self, c: &Config) -> Result<Inputs> {
        let batch = self.token_ids.len();
        let s = c.token_max_tokens;
        ensure!(
            batch > 0 && self.token_type_ids.len() == batch && self.phase_ids.len() == batch,
            "observation batch sizes disagree or are empty"
        );
        let mut tokens = Vec::with_capacity(batch * s);
        let mut types = Vec::with_capacity(batch * s);
        let mut initial = Vec::with_capacity(batch * s);
        let mut key = Vec::with_capacity(batch * s);
        let mut pool = Vec::with_capacity(batch * s);
        for (ids, type_ids) in self.token_ids.iter().zip(&self.token_type_ids) {
            ensure!(
                ids.len() == s && type_ids.len() == s,
                "observation token width must be {s}"
            );
            let any = ids.iter().any(|&id| id != 0);
            for (position, (&id, &kind)) in ids.iter().zip(type_ids).enumerate() {
                ensure!(
                    (id as usize) < c.token_vocab_size && (kind as usize) < c.token_type_vocab_size,
                    "token or type ID out of range"
                );
                tokens.push(id);
                types.push(kind);
                initial.push(if id == 0 { 0. } else { 1. });
                let safe = id != 0 || (!any && position == 0);
                key.push(if safe { 0. } else { f32::MIN });
                pool.push(if safe { 0. } else { f32::NEG_INFINITY });
            }
        }
        ensure!(
            self.phase_ids
                .iter()
                .all(|&id| (id as usize) < c.num_phases),
            "phase ID out of range"
        );
        let mut floats = std::collections::HashMap::from([
            ("initial_mask".into(), initial),
            ("key_mask".into(), key),
            ("pool_mask".into(), pool),
        ]);
        if let Some(table) = &c.match_prior {
            let odds = self
                .token_ids
                .iter()
                .map(|ids| match_log_odds(ids, table))
                .collect::<Result<Vec<_>>>()?;
            floats.insert("match_log_odds".into(), odds);
        }
        Ok(Inputs {
            floats,
            indices: IndexInputs::from([
                ("tokens".into(), tokens),
                ("token_types".into(), types),
                ("phases".into(), self.phase_ids.clone()),
            ]),
        })
    }
}

// The public token prefix is [CLS, phase, relative dealer, trump, us, them].
// Even relative seats are teammates. Negating the dealer log-odds gives
// the non-dealer team's prior without subtracting a probability near one.
fn match_log_odds(ids: &[u32], table: &[f32]) -> Result<f32> {
    let [
        _,
        _,
        dealer @ 8..=11,
        _,
        us @ 579..=637,
        them @ 579..=637,
        ..,
    ] = *ids
    else {
        anyhow::bail!("expected relative dealer and exact score tokens for match prior");
    };
    let (a, b, sign) = if dealer % 2 == 0 {
        (us, them, 1.)
    } else {
        (them, us, -1.)
    };
    let index = ((a - 579) * 59 + (b - 579)) as usize;
    let &p = table.get(index).context("missing match prior")?;
    Ok(sign * (p.ln() - (-p).ln_1p()))
}

#[cfg(test)]
mod packed_ffn_tests {
    use super::*;
    use tnsr::graph::TensorGraph;
    use tnsr::{Executor, SimpleExecutor};

    fn config() -> Config {
        Config {
            token_dim: 2,
            token_heads: 1,
            token_layers: 1,
            token_max_tokens: 128,
            token_vocab_size: 16,
            token_type_vocab_size: 2,
            phase_embed_dim: 2,
            num_phases: 2,
            use_phase_heads: true,
            use_card_conditioned_actions: true,
            use_separate_critic: false,
            use_privileged_critic: false,
            use_rope: false,
            use_swiglu: true,
            use_match_value: false,
            match_prior: None,
        }
    }

    #[test]
    fn packed_ffn_preserves_observed_rows_and_inverse_permutation() {
        let observations = Observations {
            token_ids: vec![vec![0; 128]; 2],
            token_type_ids: vec![vec![0; 128]; 2],
            phase_ids: vec![0; 2],
        };
        let (rows, restore) = observations.packed_ffn_indices(&config()).unwrap();
        assert_eq!(rows.len(), 32);
        for row in [0, 10, 11, 12, 13, 14, 128, 138, 139, 140, 141, 142] {
            assert_eq!(rows[restore[row] as usize], row as u32);
        }
        assert!(rows.windows(2).all(|pair| pair[0] < pair[1]));
        let mut permutation = restore.clone();
        permutation.sort_unstable();
        assert_eq!(permutation, (0u32..256).collect::<Vec<_>>());
    }

    #[test]
    fn packed_ffn_gather_restore_has_conservative_activation_gradients() {
        let observations = Observations {
            token_ids: vec![vec![0; 128]; 2],
            token_type_ids: vec![vec![0; 128]; 2],
            phase_ids: vec![0; 2],
        };
        let (rows, restore) = observations.packed_ffn_indices(&config()).unwrap();
        let input = Parameter::new(vec![1.; 512], vec![256, 2]);
        let packed = Tensor::from(input.clone())
            .embedding_indices(IndexTensor::constant(rows.clone(), vec![rows.len()]).unwrap());
        let table = Tensor::concat(
            &[
                packed,
                Tensor::constant(vec![0.; (256 - rows.len()) * 2], vec![256 - rows.len(), 2]),
            ],
            0,
        );
        let restored = table.embedding_indices(IndexTensor::constant(restore, vec![256]).unwrap());
        let graph: TensorGraph<f32> = restored.reduce_sum(1).reduce_sum(0).into();
        let output = *graph.toposort().last().unwrap();
        let graph = graph.with_gradients(output);
        let mut executor = SimpleExecutor::new();
        executor
            .execute(&graph, std::collections::HashMap::new())
            .unwrap();
        let gradients = executor.get_gradients(&graph);
        let gradient = &gradients[&input.id()];
        for row in 0..256 {
            let expected = if rows.binary_search(&(row as u32)).is_ok() {
                1.
            } else {
                0.
            };
            assert_eq!(&gradient[row * 2..row * 2 + 2], &[expected; 2]);
        }
    }
}

#[cfg(test)]
mod prior_tests {
    use super::*;

    #[test]
    fn dealer_probability_is_actor_relative_and_requires_exact_scores() -> Result<()> {
        let mut table = vec![0.5; 59 * 59];
        table[58 * 59 + 53] = 0.8;
        for dealer in 8..=11 {
            let same = dealer % 2 == 0;
            let (us, them) = if same { (637, 632) } else { (632, 637) };
            let odds = match_log_odds(&[1, 3, dealer, 16, us, them], &table)?;
            let expected = if same { 0.8 } else { 0.2 };
            assert!((1. / (1. + (-odds).exp()) - expected).abs() < 1e-6);
        }
        assert_eq!(match_log_odds(&[1, 3, 8, 16, 579, 579], &table)?, 0.);
        assert!(match_log_odds(&[1, 3, 8, 16, 26, 26], &table).is_err());
        assert!(match_log_odds(&[1, 3, 12, 16, 579, 579], &table).is_err());
        Ok(())
    }
}
