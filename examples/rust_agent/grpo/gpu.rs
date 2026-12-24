use super::{Batch, Graph, Options, Resume, graph, persistent, profile};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use tnsr::{
    parameters::NamedParameters,
    ptx::{
        mixed::{MixedExecutor, MixedOptions},
        resident::{AdamGroup, AdamMoments, ResidentAdam},
    },
    tensor::ValueDType,
    tile::MatMulPrecision,
};
use tnsr_lm::Decoder as RotaryDecoder;

/// A single active width bounds the memory shared with rollout inference.
/// Drop the executor before its optimizer so it releases any master leases.
struct Plan {
    width: usize,
    graph: Graph,
    root: petgraph::graph::NodeIndex,
    exec: MixedExecutor,
}

pub(super) struct Session {
    plan: Option<Plan>,
    adam: ResidentAdam,
    timestep: usize,
}

impl Session {
    pub fn new(model: &RotaryDecoder, args: &Options, resume: Resume<'_>) -> Result<Self> {
        let mut adam = ResidentAdam::new_adamw_with_graph_replay(
            model
                .parameters()
                .iter()
                .map(|(_, p)| (p.parameter.clone(), 0))
                .collect(),
            vec![AdamGroup::new(args.lr)],
        )?;
        adam.set_update_batch_size(8)?;
        if resume.step > 0 {
            let states = resume
                .moments
                .into_iter()
                .map(|(p, first, second)| (p.id(), AdamMoments { first, second }))
                .collect();
            adam.restore_moments(resume.step, &states)?;
        }
        profile::mark("optimizer_setup");
        Ok(Self {
            plan: None,
            adam,
            timestep: resume.step,
        })
    }

    pub fn update(
        &mut self,
        model: &RotaryDecoder,
        batch: &Batch,
        args: &Options,
    ) -> Result<(usize, Option<NamedParameters>, bool)> {
        let width = batch.width.next_multiple_of(64);
        ensure!(
            width <= model.config().max_sequence,
            "CUDA GRPO needs room for padding to a multiple of 64"
        );
        let reused = self.plan.as_ref().is_some_and(|plan| plan.width == width);
        if !reused {
            self.plan = None;
            let (graph, root) = graph(model, width, ValueDType::BF16, args)?;
            profile::mark("graph");
            self.adam.begin_step()?;
            let exec = self.adam.mixed_executor_with_options(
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
            if profile::enabled() {
                exec.synchronize()?;
            }
            profile::mark("executor");
            self.plan = Some(Plan {
                width,
                graph,
                root,
                exec,
            });
        }
        let Plan {
            graph, root, exec, ..
        } = self.plan.as_mut().context("missing GRPO graph")?;
        for epoch in 1..=args.epochs {
            self.adam.begin_step()?;
            let mut loss = 0.;
            for (values, indices) in batch.rows(width, args.beta) {
                self.adam.accumulate_mixed(exec, graph, values, indices)?;
                loss += exec.read(*root)?[0];
            }
            if profile::enabled() {
                exec.synchronize()?;
            }
            profile::mark("accumulate");
            ensure!(loss.is_finite(), "nonfinite GRPO loss");
            let step = self.adam.step(1.)?;
            if profile::enabled() {
                exec.synchronize()?;
            }
            profile::mark("step");
            ensure!(
                step.timestep == self.timestep + 1,
                "GRPO Adam timestep mismatch"
            );
            self.timestep = step.timestep;
            ensure!(step.gradient_norm.is_finite(), "nonfinite GRPO gradient");
            println!(
                "{}",
                json!({"epoch":epoch,"loss":loss,"gradient_norm":step.gradient_norm})
            );
        }
        exec.synchronize()?;
        profile::mark("sync");
        if !args.persistent {
            return Ok((width, None, reused));
        }
        let mut moments = self.adam.moments()?;
        let archive = persistent::snapshot(model, |id| {
            let state = moments.remove(&id).context("missing CUDA Adam state")?;
            Ok((state.first, state.second))
        })?;
        profile::mark("snapshot");
        Ok((width, Some(archive), reused))
    }
}
