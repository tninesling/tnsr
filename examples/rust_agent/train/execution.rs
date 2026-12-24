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
    tensor::{IndexTensor, TensorExpr, ValueDType},
    tile::MatMulPrecision,
    training::{MixedExecutor, MixedOptions, ResidentAdam, SequenceBuckets},
};
use tnsr_lm::{ActivationPolicy, Decoder};

struct Plan {
    graph: TensorGraph<f32, WithGrad>,
    output: NodeIndex,
    exec: MixedExecutor,
}

pub(super) struct Plans {
    plans: BTreeMap<usize, Plan>,
    width: NonZeroUsize,
    buckets: SequenceBuckets,
}

impl Plans {
    pub(super) fn new(
        adam: &ResidentAdam,
        model: &Decoder,
        activation: ActivationPolicy,
        buckets: SequenceBuckets,
        width: NonZeroUsize,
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
            let exec = adam.mixed_executor_with_options(
                &graph,
                MatMulPrecision::Tf32x3,
                MixedOptions {
                    streaming_attention_layers: model.config().effective_layers()?,
                    swiglu_pair_fusion: true,
                    incremental_allocation_reuse: true,
                    direct_master_bindings: true,
                    ..Default::default()
                },
            )?;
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

    pub(super) fn accumulate(
        &mut self,
        adam: &mut ResidentAdam,
        batch: &[Row],
        total: u64,
    ) -> Result<Metrics> {
        ensure!(total > 0, "no supervised targets");
        adam.begin_step()?;
        let mut metrics = Metrics::default();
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
            adam.accumulate_mixed(
                exec,
                graph,
                HashMap::from([("weights".into(), mb.weights)]),
                HashMap::from([("tokens".into(), mb.tokens), ("targets".into(), mb.targets)]),
            )?;
            metrics.add(
                mb.infill,
                positions,
                mb.supervised,
                exec.read(*output)?[0],
                total,
            );
        }
        ensure!(metrics.loss().is_finite(), "nonfinite loss");
        Ok(metrics)
    }
}
