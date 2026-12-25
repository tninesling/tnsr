//! Reuse one execution plan per selected shape. All plans share the same
//! resident optimizer, parameter bindings and execution stream.
use super::super::{batch::microbatches, dataset::Row, metrics::Metrics};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    num::NonZeroUsize,
    time::Instant,
};
use tnsr::{
    graph::{GradientOptions, NodeIndex, TensorGraph, WithGrad},
    ptx::mixed::ScalarHistory,
    tensor::{IndexTensor, TensorExpr, ValueDType},
    tile::MatMulPrecision,
    training::{MixedExecutor, ResidentAdam, SequenceBuckets},
};
use tnsr_lm::{ActivationPolicy, Decoder};

use super::super::optimizer::ExecutionOptions;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Pass {
    Train,
    Validate,
}

struct Plan {
    graph: TensorGraph<f32, WithGrad>,
    output: NodeIndex,
    exec: MixedExecutor,
}

pub(super) struct Plans {
    plans: BTreeMap<usize, Plan>,
    width: NonZeroUsize,
    buckets: SequenceBuckets,
    options: ExecutionOptions,
    history: Option<(usize, ScalarHistory)>,
    /// Attach construction diagnostics once, outside the timed update.
    pub(super) startup: Option<Value>,
}

impl Plans {
    pub(super) fn new(
        adam: &ResidentAdam,
        model: &Decoder,
        activation: ActivationPolicy,
        buckets: SequenceBuckets,
        width: NonZeroUsize,
        options: ExecutionOptions,
    ) -> Result<Self> {
        // Compile once per explicit shape before the timed region. A single resident
        // optimizer owns the weights and gradients for all of these graphs.
        let mut plans = BTreeMap::new();
        let mixed = options.mixed(model.config().effective_layers()?);
        let mut diagnostics = Vec::new();
        for &s in buckets.lengths() {
            let started = Instant::now();
            let input = |name| IndexTensor::input(name, vec![width.get(), s]);
            let loss = model.weighted_loss(
                input("tokens"),
                input("targets"),
                TensorExpr::input("weights", vec![width.get(), s]),
                ValueDType::BF16,
            )?;
            let mut graph = TensorGraph::new();
            let output = graph.add_expr(&loss, false);
            let graph = graph.with_gradients_with_options(
                output,
                GradientOptions {
                    compact_softmax: true,
                },
            );
            let (graph, info) = activation.apply(model, graph, true)?;
            if info.recomputed_nodes > 0 {
                let policy = if activation.checkpoint_ffn {
                    "checkpoint_ffn"
                } else {
                    "checkpoint_blocks"
                };
                eprintln!(
                    "{policy} recomputed_nodes={} redirected_edges={}",
                    info.recomputed_nodes, info.redirected_edges
                );
            }
            let exec = if options.forward_only_validation {
                adam.mixed_executor_with_validation(&graph, MatMulPrecision::Tf32x3, mixed, output)?
            } else {
                adam.mixed_executor_with_options(&graph, MatMulPrecision::Tf32x3, mixed)?
            };
            if options.native_fp8 || options.autotune_matmuls {
                let info = exec.info();
                let plan = json!({
                    "sequence": s,
                    "setup_seconds": started.elapsed().as_secs_f64(),
                    "native_fp8": options.native_fp8,
                    "fp8_weight_cache": options.fp8_weight_cache,
                    "fp8": info.fp8,
                    "bf16_tensor_core_programs": info.bf16_tensor_core_programs,
                    "autotune_matmuls": options.autotune_matmuls,
                    "autotune_reports": info.autotune_reports,
                    "autotune_cache_hits": info.autotune_cache_hits,
                    "autotune_replacements": info.autotune_replacements,
                });
                eprintln!("execution_plan={plan}");
                if options.autotune_matmuls && info.autotune_reports.is_empty() {
                    eprintln!("sequence={s} no eligible BF16 matmuls reached schedule search");
                }
                diagnostics.push(plan);
            }
            plans.insert(
                s,
                Plan {
                    graph,
                    output,
                    exec,
                },
            );
        }

        Ok(Self {
            plans,
            width,
            buckets,
            options,
            history: None,
            startup: (!diagnostics.is_empty()).then_some(Value::Array(diagnostics)),
        })
    }

    pub(super) fn synchronize(&self) -> Result<()> {
        // Any plan is sufficient because they use the same optimizer stream.
        self.plans
            .values()
            .next()
            .context("no execution shapes")?
            .exec
            .synchronize()
    }

    // Each sequence bucket owns independent cumulative counters.
    fn cache_counts(&self) -> (usize, usize) {
        self.plans.values().fold((0, 0), |(hits, misses), plan| {
            let fp8 = &plan.exec.info().fp8;
            (
                hits + fp8.weight_cache_hits,
                misses + fp8.weight_cache_misses,
            )
        })
    }

    pub(super) fn run(
        &mut self,
        adam: &mut ResidentAdam,
        batch: &[Row],
        total: u64,
        pass: Pass,
    ) -> Result<Metrics> {
        ensure!(total > 0, "no supervised targets");
        adam.begin_step()?;
        let forward_only = pass == Pass::Validate && self.options.forward_only_validation;
        let mut metrics = Metrics::default();
        let before = self.options.fp8_weight_cache.then(|| self.cache_counts());
        let mut pending = Vec::new();
        let mut history = if self.options.defer_loss_readback || forward_only {
            // One slot per segment bounds the number of executions, including
            // objective changes that force a partial microbatch.
            let required = batch.iter().map(|r| r.segment_lengths().count()).sum();
            if self
                .history
                .as_ref()
                .is_none_or(|(capacity, _)| *capacity < required)
            {
                let plan = self.plans.values().next().context("no execution shapes")?;
                self.history = Some((required, plan.exec.scalar_history(required)?));
            }
            self.history.as_mut().map(|(_, h)| h)
        } else {
            None
        };
        for mut mb in microbatches(batch, self.width, total) {
            let length = if self.buckets.lengths().len() == 1 {
                self.buckets.lengths()[0]
            } else {
                self.buckets.select(mb.max_len())?
            };
            mb.shorten(length)?;
            let Plan {
                graph,
                output,
                exec,
            } = self
                .plans
                .get_mut(&length)
                .context("missing execution bucket")?;
            let positions = mb.tokens.len();
            let inputs = HashMap::from([("weights".into(), mb.weights)]);
            let indices =
                HashMap::from([("tokens".into(), mb.tokens), ("targets".into(), mb.targets)]);
            if forward_only {
                let queue = history
                    .as_deref_mut()
                    .context("missing validation history")?;
                adam.validate_mixed(exec, graph, inputs, indices, *output, queue)?;
            } else {
                adam.accumulate_mixed(exec, graph, inputs, indices)?;
                if let Some(queue) = history.as_deref_mut() {
                    queue.record(exec, *output)?;
                }
            }
            if history.is_some() {
                pending.push((mb.infill, positions, mb.supervised));
            } else {
                metrics.add(
                    mb.infill,
                    positions,
                    mb.supervised,
                    exec.read(*output)?[0],
                    total,
                );
            }
        }
        if let Some(queue) = history {
            let losses = queue.drain()?;
            ensure!(pending.len() == losses.len(), "incomplete scalar history");
            for ((infill, positions, targets), loss) in pending.into_iter().zip(losses) {
                metrics.add(infill, positions, targets, loss, total);
            }
        }
        if let Some((old_hits, old_misses)) = before {
            let (hits, misses) = self.cache_counts();
            metrics.fp8_weight_cache = Some((hits - old_hits, misses - old_misses));
        }
        ensure!(metrics.loss().is_finite(), "nonfinite loss");
        Ok(metrics)
    }
}
