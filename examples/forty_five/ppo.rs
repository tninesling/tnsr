//! F32 PPO objective and CPU/resident CUDA optimizer orchestration matching forty-five.
pub mod checkpoint;
use super::{Model, Observations, Tensor};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;
use tnsr::graph::{NodeIndex, TensorGraph, WithGrad};
use tnsr::nn;
use tnsr::optimizer::Adam;
use tnsr::tensor::IndexTensor;
use tnsr::{Executor, Runtime};

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Anchor {
    pub probabilities: Vec<Vec<f32>>,
    pub log_probabilities: Vec<Vec<f32>>,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    pub observations: Observations,
    pub action_masks: Vec<Vec<bool>>,
    pub actions: Vec<usize>,
    pub old_log_probs: Vec<f32>,
    pub old_values: Vec<f32>,
    pub returns: Vec<f32>,
    /// Probability that the acting team wins. Never used in the PPO ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_targets: Option<Vec<f32>>,
    /// Normalize once over the entire rollout, before hand/minibatch selection.
    pub advantages: Vec<f32>,
    pub anchor: Option<Anchor>,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub learning_rate: f32,
    pub value_learning_rate: f32,
    pub entropy_coef: f32,
    pub value_coef: f32,
    pub match_value_coef: f32,
    pub clip_eps: f32,
    pub max_grad_norm: f32,
    pub anchor_kl_coef: f32,
    /// Average anchor KL over all bidding rows in this optimizer step.
    /// Keep the original per-microbatch weighting for historical checkpoints.
    pub global_bid_mean: bool,
    /// Reuse the full-size graph for short training tails. Losses ignore padded rows.
    pub pad_microbatches: bool,
    pub microbatch: usize,
    pub scheduler_updates: usize,
    pub min_learning_rate: f32,
    /// Opt into fixed parallel reduction trees. Storage and matmul stay f32.
    pub tree_reductions: bool,
    pub cuda_graphs: bool,
    /// Opt into corrected TF32 tensor-core matmuls; f32 storage/optimizer.
    pub tf32x3: bool,
    /// Experimental explicit BF16 model graph with f32 resident optimizer.
    pub mixed_bf16: bool,
    /// Experimental observable-row packing of encoder FFNs; dense attention.
    pub packed_ffn: bool,
    /// Experimental strict-f32 register-tile selection for CUDA matmuls.
    pub experimental_register_tiles: bool,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            learning_rate: 5e-5,
            value_learning_rate: 2e-4,
            entropy_coef: 0.005,
            value_coef: 0.5,
            match_value_coef: 0.,
            clip_eps: 0.2,
            max_grad_norm: 0.5,
            anchor_kl_coef: 0.,
            global_bid_mean: false,
            pad_microbatches: false,
            microbatch: 1024,
            scheduler_updates: 1000,
            min_learning_rate: 1e-6,
            tree_reductions: false,
            cuda_graphs: false,
            tf32x3: false,
            mixed_bf16: false,
            packed_ffn: false,
            experimental_register_tiles: false,
        }
    }
}
impl Settings {
    fn validate(&self) -> Result<()> {
        ensure!(
            !self.packed_ffn || !self.mixed_bf16,
            "packed FFN prototype currently supports f32 model graphs only"
        );
        ensure!(
            [
                self.learning_rate,
                self.value_learning_rate,
                self.entropy_coef,
                self.value_coef,
                self.match_value_coef,
                self.max_grad_norm,
                self.anchor_kl_coef,
                self.min_learning_rate
            ]
            .iter()
            .all(|x| x.is_finite() && *x >= 0.),
            "PPO coefficients/rates must be finite and nonnegative"
        );
        ensure!(
            self.clip_eps.is_finite() && self.clip_eps > 0. && self.clip_eps < 1.,
            "PPO clipping epsilon must lie in (0,1)"
        );
        ensure!(
            self.microbatch > 0 && self.scheduler_updates > 0,
            "PPO microbatch/schedule must be nonempty"
        );
        ensure!(
            self.min_learning_rate <= self.learning_rate.min(self.value_learning_rate),
            "minimum learning rate exceeds initial rate"
        );
        ensure!(
            !self.mixed_bf16 || (self.tree_reductions && self.tf32x3),
            "mixed BF16 requires tree reductions and TF32x3 for f32 contractions"
        );
        Ok(())
    }
}
/// Slice all feeds identically. Repeat a legal row so the padded forward and
/// backward passes stay finite even before applying the loss masks.
struct Chunk {
    start: usize,
    end: usize,
    width: usize,
}

impl Chunk {
    fn rows<T: Clone>(&self, all: &[T]) -> Vec<T> {
        let mut rows = all[self.start..self.end].to_vec();
        rows.resize_with(self.width, || all[self.end - 1].clone());
        rows
    }
}

impl Batch {
    fn validate(&self, model: &Model, settings: &Settings) -> Result<()> {
        self.observations.inputs(&model.config)?;
        let n = self.actions.len();
        ensure!(
            n > 0 && self.observations.token_ids.len() == n && self.action_masks.len() == n,
            "PPO batch sizes disagree"
        );
        for data in [
            &self.old_log_probs,
            &self.old_values,
            &self.returns,
            &self.advantages,
        ] {
            ensure!(
                data.len() == n && data.iter().all(|x| x.is_finite()),
                "invalid PPO scalar input"
            );
        }
        ensure!(
            self.match_targets.is_some() == model.config.use_match_value
                && (model.config.use_match_value || settings.match_value_coef == 0.),
            "match probability head and targets must be enabled together"
        );
        if let Some(targets) = &self.match_targets {
            ensure!(
                targets.len() == n && targets.iter().all(|x| (0.0..=1.0).contains(x)),
                "expected one match probability in [0,1] per decision"
            );
        }
        for (mask, &action) in self.action_masks.iter().zip(&self.actions) {
            ensure!(
                mask.len() == 46 && action < 46 && mask[action],
                "PPO selected action must be legal"
            );
        }
        ensure!(
            settings.anchor_kl_coef == 0. || self.anchor.is_some(),
            "bidding KL requires frozen anchor outputs"
        );
        if let Some(anchor) = &self.anchor {
            ensure!(
                anchor.probabilities.len() == n && anchor.log_probabilities.len() == n,
                "anchor batch size mismatch"
            );
            for (i, (probs, logs)) in anchor
                .probabilities
                .iter()
                .zip(&anchor.log_probabilities)
                .enumerate()
            {
                ensure!(
                    probs.len() == 46
                        && logs.len() == 46
                        && probs.iter().all(|p| p.is_finite() && *p >= 0. && *p <= 1.)
                        && logs.iter().all(|p| p.is_finite()),
                    "invalid anchor distribution"
                );
                ensure!(
                    (probs.iter().sum::<f32>() - 1.).abs() < 1e-4,
                    "anchor probabilities must sum to one"
                );
                ensure!(
                    probs
                        .iter()
                        .zip(&self.action_masks[i])
                        .all(|(p, valid)| *valid || *p == 0.),
                    "anchor assigns probability to illegal action"
                );
            }
        }
        Ok(())
    }
    fn slice(&self, chunk: &Chunk) -> Self {
        Self {
            observations: Observations {
                token_ids: chunk.rows(&self.observations.token_ids),
                token_type_ids: chunk.rows(&self.observations.token_type_ids),
                phase_ids: chunk.rows(&self.observations.phase_ids),
            },
            action_masks: chunk.rows(&self.action_masks),
            actions: chunk.rows(&self.actions),
            old_log_probs: chunk.rows(&self.old_log_probs),
            old_values: chunk.rows(&self.old_values),
            returns: chunk.rows(&self.returns),
            match_targets: self.match_targets.as_ref().map(|v| chunk.rows(v)),
            advantages: chunk.rows(&self.advantages),
            anchor: self.anchor.as_ref().map(|a| Anchor {
                probabilities: chunk.rows(&a.probabilities),
                log_probabilities: chunk.rows(&a.log_probabilities),
            }),
        }
    }
}
struct Compiled {
    graph: TensorGraph<f32, WithGrad>,
    output: NodeIndex,
    executor: Runtime<f32>,
    #[cfg(feature = "cuda")]
    mixed: Option<tnsr::ptx::mixed::MixedExecutor>,
    split_k_contractions: usize,
    #[cfg(feature = "cuda")]
    profile_dumped: bool,
}
fn build(
    model: &Model,
    n: usize,
    clip: f32,
    split_k: bool,
    mixed_bf16: bool,
    packed_ffn_rows: Option<usize>,
    padded: bool,
) -> Result<(TensorGraph<f32, WithGrad>, NodeIndex, usize)> {
    let (logits, values) = if mixed_bf16 {
        model.forward_mixed(n)?
    } else if let Some(rows) = packed_ffn_rows {
        model.forward_packed_ffn(n, rows)?
    } else {
        model.forward(n)?
    };
    let valid = Tensor::input("action_valid", vec![n, 46]);
    let logits = logits + Tensor::input("action_offset", vec![n, 46]);
    let maximum = logits.clone().reduce_max(1);
    let shifted = logits.clone() - maximum.clone().broadcast(vec![n, 46]);
    let normalizer = maximum + shifted.exp().reduce_sum(1).log();
    let logs = (logits.clone() - normalizer.broadcast(vec![n, 46])).mask(valid.clone());
    let selected = (-logits
        .clone()
        .indexed_cross_entropy_indices(IndexTensor::input("actions", vec![n])))
    .reshape(vec![n, 1]);
    let probabilities = nn::softmax(logits, 1);
    // Use one mask and one true denominator for every transition-based term.
    // The bidding KL has its own, narrower population.
    let row_mask = Tensor::input("row_mask", vec![n, 1]);
    let row_recip = Tensor::input("row_recip", vec![]);
    let row_mean = |rows: Tensor| {
        if padded {
            rows.mask(row_mask.clone()).reduce_sum(0) * row_recip.clone()
        } else {
            rows.mean_all()
        }
    };
    let entropy = row_mean(-(probabilities * logs.clone()).reduce_sum(1));
    let log_ratio = selected - Tensor::input("old_log_probs", vec![n, 1]);
    let ratios = log_ratio.clone().exp();
    let advantages = Tensor::input("advantages", vec![n, 1]);
    let policy = -row_mean(nn::minimum(
        ratios.clone() * advantages.clone(),
        nn::clamp(ratios.clone(), 1. - clip, 1. + clip) * advantages,
    ));
    let (values, match_loss) = if model.config.use_match_value {
        let delta = values.clone().narrow(1, 1, 1) - Tensor::input("match_targets", vec![n, 1]);
        (
            values.narrow(1, 0, 1),
            Some(row_mean(delta.clone() * delta)),
        )
    } else {
        (values, None)
    };
    let old_values = Tensor::input("old_values", vec![n, 1]);
    let returns = Tensor::input("returns", vec![n, 1]);
    let difference = values.clone() - returns.clone();
    let clipped = old_values.clone() + nn::clamp(values - old_values, -clip, clip) - returns;
    let value = row_mean(nn::maximum(
        difference.clone() * difference,
        clipped.clone() * clipped,
    ));
    let anchor = (Tensor::input("anchor_probs", vec![n, 46])
        * (Tensor::input("anchor_logs", vec![n, 46]) - logs))
        .reduce_sum(1)
        .mask(Tensor::input("bidding", vec![n, 1]))
        .reduce_sum(0)
        * Tensor::input("bid_recip", vec![]);
    let approx_kl = row_mean((ratios.clone() - 1.) - log_ratio);
    let clip_fraction =
        row_mean((ratios.clone() - 1.).gt(clip) + (Tensor::from(1.) - ratios).gt(clip));
    let loss = policy.clone() + value.clone() * Tensor::input("value_coef", vec![])
        - entropy.clone() * Tensor::input("entropy_coef", vec![])
        + anchor.clone() * Tensor::input("anchor_coef", vec![]);
    let loss = if let Some(extra) = &match_loss {
        loss + extra.clone() * Tensor::input("match_value_coef", vec![])
    } else {
        loss
    };
    let weighted = loss.clone() * Tensor::input("gradient_weight", vec![]);
    let parts: Vec<_> = [
        loss,
        policy,
        value,
        entropy,
        anchor,
        approx_kl,
        clip_fraction,
    ]
    .into_iter()
    .chain(match_loss)
    .chain([weighted])
    .map(|x| x.reshape(vec![1]))
    .collect();
    let graph: TensorGraph<f32> = Tensor::concat(&parts, 0).into();
    let output = graph
        .toposort()
        .last()
        .copied()
        .context("empty PPO graph")?;
    let loss_node = *graph
        .inputs(output)
        .last()
        .context("missing weighted PPO objective")?;
    let mut graph = graph.with_gradients(loss_node);
    let split_count = if split_k {
        graph.split_long_matmul_gradients()?
    } else {
        0
    };
    Ok((graph, output, split_count))
}
fn inputs(
    batch: &Batch,
    model: &Model,
    settings: &Settings,
    weight: f32,
    total_bids: Option<usize>,
    real_rows: usize,
) -> Result<super::Inputs> {
    let mut inputs = batch.observations.inputs(&model.config)?;
    if settings.mixed_bf16
        && let Some(mask) = inputs.floats.get_mut("key_mask")
    {
        for value in mask {
            if *value == f32::MIN {
                *value = half::bf16::MIN.to_f32();
            }
        }
    }
    let n = batch.actions.len();
    if settings.pad_microbatches {
        let mut mask = vec![0.; n];
        mask[..real_rows].fill(1.);
        inputs.floats.insert("row_mask".into(), mask);
        inputs
            .floats
            .insert("row_recip".into(), vec![(real_rows as f32).recip()]);
    }
    let mut valid = Vec::with_capacity(n * 46);
    let mut offsets = Vec::with_capacity(n * 46);
    inputs.indices.insert(
        "actions".into(),
        batch
            .actions
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<std::result::Result<_, _>>()?,
    );
    for mask in &batch.action_masks {
        for &legal in mask {
            valid.push(if legal { 1. } else { 0. });
            offsets.push(if legal { 0. } else { f32::NEG_INFINITY });
        }
    }
    let mut bidding: Vec<f32> = batch
        .observations
        .phase_ids
        .iter()
        .map(|&phase| if phase == 1 { 1. } else { 0. })
        .collect();
    bidding[real_rows..].fill(0.);
    // Both loss and metrics multiply by weight outside this reduction.
    // Cancel that factor for the bid term only when using the global mean.
    let bid_count = match total_bids {
        Some(count) => count as f32 * weight,
        None => bidding.iter().sum::<f32>(),
    };
    let (probs, logs) = batch
        .anchor
        .as_ref()
        .map(|a| {
            (
                a.probabilities.iter().flatten().copied().collect(),
                a.log_probabilities.iter().flatten().copied().collect(),
            )
        })
        .unwrap_or_else(|| (vec![0.; n * 46], vec![0.; n * 46]));
    for (name, data) in [
        ("action_valid", valid),
        ("action_offset", offsets),
        ("old_log_probs", batch.old_log_probs.clone()),
        ("old_values", batch.old_values.clone()),
        ("returns", batch.returns.clone()),
        ("advantages", batch.advantages.clone()),
        ("anchor_probs", probs),
        ("anchor_logs", logs),
        ("bidding", bidding),
        (
            "bid_recip",
            vec![if bid_count > 0. {
                bid_count.recip()
            } else {
                0.
            }],
        ),
        ("value_coef", vec![settings.value_coef]),
        ("entropy_coef", vec![settings.entropy_coef]),
        ("anchor_coef", vec![settings.anchor_kl_coef]),
        ("gradient_weight", vec![weight]),
    ] {
        inputs.floats.insert(name.into(), data);
    }
    if let Some(targets) = &batch.match_targets {
        inputs
            .floats
            .insert("match_targets".into(), targets.clone());
        inputs
            .floats
            .insert("match_value_coef".into(), vec![settings.match_value_coef]);
    }
    Ok(inputs)
}

pub struct Trainer {
    policy: Adam<f32>,
    value: Adam<f32>,
    initial: Settings,
    backend: String,
    steps: usize,
    schedule_update: Option<usize>,
    compiled: HashMap<(usize, u32, usize), Compiled>,
    profile: bool,
    #[cfg(feature = "cuda")]
    resident: Option<tnsr::ptx::resident::ResidentAdam>,
}
impl Trainer {
    pub fn new(settings: &Settings, backend: String) -> Result<Self> {
        settings.validate()?;
        ensure!(
            !(settings.tree_reductions
                || settings.cuda_graphs
                || settings.tf32x3
                || settings.mixed_bf16
                || settings.experimental_register_tiles)
                || backend == "cuda",
            "tree reductions, CUDA Graphs and TF32x3 require the CUDA backend"
        );
        Ok(Self {
            #[cfg(feature = "cuda")]
            resident: None,
            policy: Adam::new(settings.learning_rate),
            value: Adam::new(settings.value_learning_rate),
            initial: settings.clone(),
            backend,
            steps: 0,
            schedule_update: None,
            compiled: HashMap::new(),
            profile: std::env::var("TNSR_PROFILE_PPO").as_deref() == Ok("1"),
        })
    }
    #[cfg(feature = "cuda")]
    fn resident_optimizer(&self, model: &Model) -> Result<tnsr::ptx::resident::ResidentAdam> {
        let settings = &self.initial;
        use tnsr::ptx::resident::{AdamGroup, ResidentAdam};
        let parameters = model
            .parameters
            .iter()
            .map(|(_, entry)| {
                (
                    entry.parameter.clone(),
                    usize::from(entry.group != "policy"),
                )
            })
            .collect();
        let constructor = if settings.cuda_graphs {
            ResidentAdam::new_with_graph_replay
        } else {
            ResidentAdam::new
        };
        constructor(
            parameters,
            vec![
                AdamGroup::new(settings.learning_rate),
                AdamGroup::new(settings.value_learning_rate),
            ],
        )
    }
    pub fn step(
        &mut self,
        model: &Model,
        batch: &Batch,
        settings: &Settings,
        return_gradients: bool,
    ) -> Result<serde_json::Value> {
        let total_started = Instant::now();
        let mut timing = [0f64; 7];
        let kernel_launches = std::cell::Cell::new(0usize);
        let graph_launches = std::cell::Cell::new(0usize);
        let materialized_bytes = std::cell::Cell::new(0usize);
        let intermediate_bytes = std::cell::Cell::new(0usize);
        let mut graph_nodes = 0usize;
        settings.validate()?;
        batch.validate(model, settings)?;
        ensure!(
            settings.learning_rate == self.initial.learning_rate
                && settings.value_learning_rate == self.initial.value_learning_rate
                && settings.scheduler_updates == self.initial.scheduler_updates
                && settings.min_learning_rate == self.initial.min_learning_rate
                && settings.global_bid_mean == self.initial.global_bid_mean
                && settings.pad_microbatches == self.initial.pad_microbatches
                && settings.tree_reductions == self.initial.tree_reductions
                && settings.cuda_graphs == self.initial.cuda_graphs
                && settings.tf32x3 == self.initial.tf32x3
                && settings.mixed_bf16 == self.initial.mixed_bf16
                && settings.packed_ffn == self.initial.packed_ffn
                && settings.experimental_register_tiles == self.initial.experimental_register_tiles,
            "optimizer initial rates/schedule/execution policy cannot change without starting a fresh worker"
        );
        #[cfg(feature = "cuda")]
        {
            let started = Instant::now();
            if self.backend == "cuda" && self.resident.is_none() {
                self.resident = Some(self.resident_optimizer(model)?);
            }
            if let Some(resident) = &mut self.resident {
                resident.begin_step()?;
            }
            timing[0] += started.elapsed().as_secs_f64();
        }
        #[cfg(feature = "cuda")]
        let using_resident = self.resident.is_some();
        #[cfg(not(feature = "cuda"))]
        let using_resident = false;
        let n = batch.actions.len();
        let total_bids = settings.global_bid_mean.then(|| {
            batch
                .observations
                .phase_ids
                .iter()
                .filter(|&&phase| phase == 1)
                .count()
        });
        let mut accumulated: HashMap<usize, Vec<f32>> = HashMap::new();
        let mut metrics = vec![0f64; 7 + usize::from(model.config.use_match_value)];
        let mut update_graph = None;
        let mut new_shapes = 0;
        let mut padded_rows = 0;
        for start in (0..n).step_by(settings.microbatch) {
            let end = (start + settings.microbatch).min(n);
            let real_rows = end - start;
            let size = if settings.pad_microbatches {
                settings.microbatch
            } else {
                real_rows
            };
            padded_rows += size - real_rows;
            let micro = batch.slice(&Chunk {
                start,
                end,
                width: size,
            });
            let weight = real_rows as f32 / n as f32;
            let started = Instant::now();
            let packed_indices = if settings.packed_ffn {
                Some(micro.observations.packed_ffn_indices(&model.config)?)
            } else {
                None
            };
            let packed_rows = packed_indices.as_ref().map(|(rows, _)| rows.len());
            let key = (size, settings.clip_eps.to_bits(), packed_rows.unwrap_or(0));
            if !self.compiled.contains_key(&key) {
                new_shapes += 1;
                let (graph, output, split_k_contractions) = build(
                    model,
                    size,
                    settings.clip_eps,
                    self.backend == "cuda" && settings.tf32x3 && settings.tree_reductions,
                    settings.mixed_bf16,
                    packed_rows,
                    settings.pad_microbatches,
                )?;
                #[cfg(feature = "cuda")]
                let mixed = if settings.mixed_bf16 {
                    Some(
                        self.resident
                            .as_ref()
                            .context("mixed PPO requires resident Adam")?
                            .mixed_executor(&graph, tnsr::tile::MatMulPrecision::Tf32x3)?,
                    )
                } else {
                    None
                };
                #[cfg(feature = "cuda")]
                let executor = if settings.mixed_bf16 {
                    super::runtime("cpu")?
                } else if let Some(resident) = &self.resident {
                    let mode = if settings.tree_reductions {
                        tnsr::ptx::PtxReductionMode::DeterministicTree
                    } else {
                        tnsr::ptx::PtxReductionMode::Strict
                    };
                    let mut executor = resident.executor_with_reduction_mode(mode)?;
                    executor.set_experimental_register_tiles(settings.experimental_register_tiles);
                    executor.set_matmul_precision(if settings.tf32x3 {
                        tnsr::tile::MatMulPrecision::Tf32x3
                    } else {
                        tnsr::tile::MatMulPrecision::StrictF32
                    });
                    Runtime::Ptx(executor)
                } else {
                    super::runtime(&self.backend)?
                };
                #[cfg(not(feature = "cuda"))]
                let executor = super::runtime(&self.backend)?;
                if self.compiled.len() >= 8
                    && let Some(key) = self.compiled.keys().min().copied()
                {
                    self.compiled.remove(&key);
                }
                self.compiled.insert(
                    key,
                    Compiled {
                        #[cfg(feature = "cuda")]
                        profile_dumped: false,
                        split_k_contractions,
                        graph,
                        output,
                        executor,
                        #[cfg(feature = "cuda")]
                        mixed,
                    },
                );
            }
            timing[0] += started.elapsed().as_secs_f64();
            let compiled = self
                .compiled
                .get_mut(&key)
                .context("PPO compilation cache missing")?;
            let started = Instant::now();
            let mut feeds = inputs(&micro, model, settings, weight, total_bids, real_rows)?;
            if let Some((rows, restore)) = packed_indices {
                feeds.indices.insert("ffn_rows".into(), rows);
                feeds.indices.insert("ffn_restore".into(), restore);
            }
            timing[1] += started.elapsed().as_secs_f64();
            let started = Instant::now();
            #[cfg(feature = "cuda")]
            if let Some(executor) = &mut compiled.mixed {
                self.resident
                    .as_mut()
                    .context("mixed resident owner missing")?
                    .accumulate_mixed(executor, &compiled.graph, feeds.floats, feeds.indices)?;
                kernel_launches.set(kernel_launches.get() + executor.info().kernels);
                graph_launches.set(graph_launches.get() + usize::from(executor.info().replay));
                materialized_bytes.set(
                    materialized_bytes.get()
                        + executor.info().f32_bytes
                        + executor.info().bf16_bytes,
                );
            } else if let (Some(resident), Runtime::Ptx(executor)) =
                (&mut self.resident, &mut compiled.executor)
            {
                resident.accumulate_with_indices(
                    executor,
                    &compiled.graph,
                    feeds.floats,
                    feeds.indices,
                )?;
            } else {
                compiled.executor.execute_with_indices(
                    &compiled.graph,
                    feeds.floats,
                    feeds.indices,
                )?;
            }
            #[cfg(not(feature = "cuda"))]
            compiled
                .executor
                .execute_with_indices(&compiled.graph, feeds.floats, feeds.indices)?;
            timing[2] += started.elapsed().as_secs_f64();
            #[cfg(feature = "cuda")]
            if self.profile
                && !compiled.profile_dumped
                && let Some(mixed) = &compiled.mixed
                && let Some(directory) = std::env::var_os("TNSR_PROFILE_PPO_DUMP")
            {
                use std::io::Write;
                let directory = std::path::PathBuf::from(directory);
                std::fs::create_dir_all(&directory)?;
                let path = directory.join(format!("mixed-micro-{size}.json"));
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(path)?;
                file.write_all(serde_json::to_string_pretty(&mixed.kernel_labels())?.as_bytes())?;
                compiled.profile_dumped = true;
            }
            #[cfg(feature = "cuda")]
            if let Runtime::Ptx(executor) = &compiled.executor {
                if self.profile
                    && !compiled.profile_dumped
                    && let Some(directory) = std::env::var_os("TNSR_PROFILE_PPO_DUMP")
                {
                    let directory = std::path::PathBuf::from(directory);
                    std::fs::create_dir_all(&directory).context("create PPO profile directory")?;
                    let mut stem = format!("micro-{size}-clip-{:08x}", settings.clip_eps.to_bits());
                    if let Some(rows) = packed_rows {
                        stem.push_str(&format!("-packed-ffn-{rows}"));
                    }
                    let path = directory.join(format!("{stem}.plan"));
                    let write_new = |path: &std::path::Path, contents: &str| -> Result<()> {
                        use std::io::Write;
                        let mut file = std::fs::OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .open(path)
                            .context(
                                "PPO profile files already exist; use a fresh dump directory",
                            )?;
                        file.write_all(contents.as_bytes())
                            .context("write PPO profile artifact")
                    };
                    write_new(&path, &executor.describe_plan(&compiled.graph)?)?;
                    write_new(
                        &directory.join(format!("{stem}.ptx")),
                        &executor
                            .module_source()
                            .context("missing profiled PPO module")?,
                    )?;
                    compiled.profile_dumped = true;
                }
                let execution = executor.execution_metrics();
                graph_launches.set(graph_launches.get() + execution.graph_launches);
                kernel_launches.set(kernel_launches.get() + execution.kernel_launches);
                materialized_bytes.set(materialized_bytes.get() + execution.materialized_bytes);
                intermediate_bytes
                    .set(intermediate_bytes.get() + execution.intermediate_materialized_bytes);
            }
            graph_nodes = compiled.graph.graph.node_count();
            let started = Instant::now();
            #[cfg(feature = "cuda")]
            let values = if let Some(executor) = &compiled.mixed {
                executor.read(compiled.output)?
            } else {
                compiled
                    .executor
                    .get_value(compiled.output)
                    .context("PPO metrics output was not retained")?
            };
            #[cfg(not(feature = "cuda"))]
            let values = compiled
                .executor
                .get_value(compiled.output)
                .context("PPO metrics output was not retained")?;
            ensure!(
                values.len() == metrics.len() + 1 && values.iter().all(|x| x.is_finite()),
                "PPO produced nonfinite losses"
            );
            for (target, &value) in metrics.iter_mut().zip(&values) {
                *target += f64::from(value) * f64::from(weight);
            }
            timing[3] += started.elapsed().as_secs_f64();
            let started = Instant::now();
            if using_resident {
                update_graph = Some(key);
                continue;
            }
            let gradients = compiled.executor.get_gradients(&compiled.graph);
            timing[4] += started.elapsed().as_secs_f64();
            let started = Instant::now();
            for (id, gradient) in gradients {
                ensure!(
                    gradient.iter().all(|x| x.is_finite()),
                    "PPO produced nonfinite gradients"
                );
                let target = accumulated
                    .entry(id)
                    .or_insert_with(|| vec![0.; gradient.len()]);
                ensure!(
                    target.len() == gradient.len(),
                    "microbatch gradient shapes disagree"
                );
                for (target, value) in target.iter_mut().zip(gradient) {
                    *target += value;
                }
            }
            timing[5] += started.elapsed().as_secs_f64();
            update_graph = Some(key);
        }
        let started = Instant::now();
        #[cfg(feature = "cuda")]
        let resident_result = if let Some(resident) = &mut self.resident {
            let status = resident.step(settings.max_grad_norm)?;
            kernel_launches.set(status.kernel_launches);
            let mut named = serde_json::Map::new();
            if return_gradients {
                let gradients = resident.gradients()?;
                for (name, entry) in model.parameters.iter() {
                    named.insert(
                        name.into(),
                        serde_json::json!(
                            gradients
                                .get(&entry.parameter.id())
                                .context("missing resident model gradient")?
                        ),
                    );
                }
            }
            Some((status.gradient_norm, status.gradient_scale, named))
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let resident_result: Option<(
            f64,
            f32,
            serde_json::Map<String, serde_json::Value>,
        )> = None;
        let (norm, scale, named) = if let Some(result) = resident_result {
            result
        } else {
            self.cpu_update(model, accumulated, update_graph, settings, return_gradients)?
        };
        self.steps += 1;
        // Persist runtime coefficients in addition to the immutable optimizer settings.
        self.initial.clone_from(settings);
        timing[6] += started.elapsed().as_secs_f64();
        let keys = [
            "loss",
            "policy_loss",
            "value_loss",
            "entropy",
            "bid_anchor_kl",
            "approx_kl",
            "clip_fraction",
            "match_value_loss",
        ];
        let metrics: serde_json::Map<_, _> = keys
            .into_iter()
            .zip(metrics)
            .map(|(key, value)| (key.into(), serde_json::json!(value)))
            .collect();
        let mut result = serde_json::json!({"metrics":metrics,"gradient_norm_before_clip":norm,"gradient_scale":scale,"optimizer_steps":self.steps,"compiled_shapes":self.compiled.len(),"split_k_contractions":self.compiled.values().map(|compiled|compiled.split_k_contractions).sum::<usize>()});
        result["new_shapes"] = serde_json::json!(new_shapes);
        result["padded_rows"] = serde_json::json!(padded_rows);
        result["matmul_precision"] = serde_json::json!(if settings.mixed_bf16 {
            "mixed_bf16"
        } else if settings.tf32x3 {
            "tf32x3"
        } else {
            "strict_f32"
        });
        if settings.packed_ffn {
            result["packed_ffn"] = serde_json::json!({
                "enabled":true,
                "capacities":self.compiled.keys().map(|&(_, _, rows)| rows).collect::<Vec<_>>()
            });
        }
        #[cfg(feature = "cuda")]
        if settings.cuda_graphs {
            let states: Vec<_> = self
                .compiled
                .values()
                .filter_map(|compiled| {
                    if let Runtime::Ptx(executor) = &compiled.executor {
                        Some(executor.replay_metrics())
                    } else {
                        None
                    }
                })
                .collect();
            result["cuda_graphs"] = serde_json::json!({
                "active_shapes":states.iter().filter(|state| state.active).count(),
                "captures":states.iter().map(|state| state.captures).sum::<usize>(),
                "warmup_executions":states.iter().map(|state| state.warmup_executions).sum::<usize>(),
                "graph_launches":graph_launches.get(),
                "fallbacks":states.iter().map(|state| state.fallbacks).sum::<usize>(),
                "stable_binding_bytes":states.iter().map(|state| state.stable_binding_bytes).sum::<usize>(),
                "fallback_reasons":states.iter().filter_map(|state| state.last_fallback.as_deref()).collect::<Vec<_>>()
            });
        }
        #[cfg(feature = "cuda")]
        if settings.mixed_bf16 {
            let infos: Vec<_> = self
                .compiled
                .values()
                .filter_map(|c| c.mixed.as_ref().map(|m| m.info()))
                .collect();
            result["mixed_graph"] = serde_json::json!(infos);
            result["mixed_transfers"] = serde_json::json!(
                self.compiled
                    .values()
                    .filter_map(|c| c.mixed.as_ref().map(|m| m.transfers()))
                    .collect::<Vec<_>>()
            );
            if settings.cuda_graphs {
                result["cuda_graphs"] = serde_json::json!({
                    "active_shapes":infos.iter().filter(|i| i.replay).count(), "captures":infos.iter().filter(|i| i.replay).count(),
                    "warmup_executions":infos.len(), "graph_launches":graph_launches.get(), "fallbacks":0,
                    "stable_binding_bytes":infos.iter().map(|i| i.f32_bytes+i.bf16_bytes).sum::<usize>(), "fallback_reasons":[]
                });
            }
        }
        if self.profile {
            result["profile"] = serde_json::json!({
                "compile_cache_seconds":timing[0], "input_seconds":timing[1],
                "execute_seconds":timing[2], "metrics_seconds":timing[3],
                "gradient_extraction_seconds":timing[4], "accumulate_seconds":timing[5],
                "clip_adam_finite_check_seconds":timing[6],
                "total_seconds":total_started.elapsed().as_secs_f64(),
                "kernel_launches":kernel_launches.get(),"graph_nodes":graph_nodes,
                "graph_launches":graph_launches.get(),
                "materialized_bytes":if settings.mixed_bf16 { None } else { Some(materialized_bytes.get()) },
                "intermediate_materialized_bytes":if settings.mixed_bf16 { None } else { Some(intermediate_bytes.get()) }
            });
        }
        #[cfg(feature = "cuda")]
        if self.profile {
            let mut modules: Vec<_> = self.compiled.iter().filter_map(|(&(size, _, _), compiled)| {
                let Runtime::Ptx(executor) = &compiled.executor else {return None;};
                let stats = executor.compile_metrics();
                Some((size, serde_json::json!({
                    "microbatch":size, "split_k_contractions":compiled.split_k_contractions, "planned_kernels":stats.generated_kernels,
                    "unique_kernels":stats.unique_kernels, "ptx_bytes":stats.ptx_source_bytes,
                    "total_seconds":stats.compile_time.as_secs_f64(),
                    "module_load_seconds":stats.module_load_time.as_secs_f64()
                })))
            }).collect();
            modules.sort_by_key(|(size, _)| *size);
            result["cuda_compile"] =
                serde_json::Value::Array(modules.into_iter().map(|(_, stats)| stats).collect());
        }
        if return_gradients {
            result["gradients"] = serde_json::Value::Object(named);
        }
        Ok(result)
    }
    fn cpu_update(
        &mut self,
        model: &Model,
        mut accumulated: HashMap<usize, Vec<f32>>,
        update_graph: Option<(usize, u32, usize)>,
        settings: &Settings,
        return_gradients: bool,
    ) -> Result<(f64, f32, serde_json::Map<String, serde_json::Value>)> {
        // Parameter IDs and hash iteration order can change on a cold restart.
        let norm = model
            .parameters
            .iter()
            .filter_map(|(_, entry)| accumulated.get(&entry.parameter.id()))
            .flatten()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        let scale = if settings.max_grad_norm > 0. {
            (f64::from(settings.max_grad_norm) / (norm + 1e-6)).min(1.) as f32
        } else {
            1.
        };
        for gradient in accumulated.values_mut() {
            for value in gradient {
                *value *= scale;
            }
        }
        let mut named = serde_json::Map::new();
        for (name, entry) in model.parameters.iter() {
            let gradient = accumulated
                .get(&entry.parameter.id())
                .with_context(|| format!("missing model gradient: {name}"))?;
            ensure!(
                gradient.len() == entry.parameter.shape().iter().product::<usize>(),
                "{name}: gradient shape mismatch"
            );
            if return_gradients {
                named.insert(name.into(), serde_json::json!(gradient));
            }
        }
        let (policy, value): (HashMap<_, _>, HashMap<_, _>) =
            accumulated.into_iter().partition(|(id, _)| {
                model
                    .parameters
                    .iter()
                    .any(|(_, entry)| entry.parameter.id() == *id && entry.group == "policy")
            });
        let graph = &self
            .compiled
            .get(&update_graph.context("no PPO microbatches")?)
            .context("update graph missing")?
            .graph;
        self.policy.step(graph, &policy);
        self.value.step(graph, &value);
        ensure!(
            model.parameters.iter().all(|(_, entry)| entry
                .parameter
                .values()
                .is_ok_and(|values| values.iter().all(|x| x.is_finite()))),
            "Adam produced invalid parameters"
        );
        Ok((norm, scale, named))
    }

    /// The existing trainer advances its schedule per rollout, not per minibatch.
    pub fn advance_schedule(&mut self, update: usize) -> Result<serde_json::Value> {
        ensure!(
            update <= self.initial.scheduler_updates,
            "schedule update exceeds configured horizon"
        );
        let factor = 0.5
            * (1.
                + (std::f64::consts::PI * update as f64 / self.initial.scheduler_updates as f64)
                    .cos());
        let rate = |initial: f32| {
            self.initial.min_learning_rate
                + (initial - self.initial.min_learning_rate) * factor as f32
        };
        let policy = rate(self.initial.learning_rate);
        let value = rate(self.initial.value_learning_rate);
        self.policy.set_learning_rate(policy)?;
        self.value.set_learning_rate(value)?;
        #[cfg(feature = "cuda")]
        if let Some(resident) = &mut self.resident {
            resident.set_learning_rate(0, policy)?;
            resident.set_learning_rate(1, value)?;
        }
        self.schedule_update = Some(update);
        Ok(
            serde_json::json!({"policy_learning_rate":policy,"value_learning_rate":value,"schedule_update":update}),
        )
    }
}

#[cfg(test)]
mod padding_tests;
