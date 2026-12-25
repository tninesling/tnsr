//! Reuse one execution plan per selected shape. All plans share the same
//! resident optimizer, parameter bindings and execution stream.
use super::super::{batch::microbatches, dataset::Row, metrics::Metrics};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, HashMap},
    num::NonZeroUsize,
};
use tnsr::{
    graph::{GradientOptions, NodeIndex, TensorGraph, WithGrad},
    ptx::mixed::ScalarHistory,
    tensor::{IndexTensor, TensorExpr, ValueDType},
    tile::MatMulPrecision,
    training::{MixedExecutor, MixedOptions, ResidentAdam, SequenceBuckets},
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
        for &s in buckets.lengths() {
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
            let mixed = MixedOptions {
                native_fp8: options.native_fp8,
                fp8_weight_cache: options.fp8_weight_cache,
                streaming_attention_layers: model.config().effective_layers()?,
                swiglu_pair_fusion: true,
                incremental_allocation_reuse: true,
                direct_master_bindings: true,
                ..Default::default()
            };
            let exec = if options.forward_only_validation {
                adam.mixed_executor_with_validation(&graph, MatMulPrecision::Tf32x3, mixed, output)?
            } else {
                adam.mixed_executor_with_options(&graph, MatMulPrecision::Tf32x3, mixed)?
            };
            if options.native_fp8 {
                eprintln!("sequence={s} native_fp8={:?}", exec.info().fp8);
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
        ensure!(metrics.loss().is_finite(), "nonfinite loss");
        Ok(metrics)
    }
}
