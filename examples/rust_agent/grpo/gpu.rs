use super::{Batch, Options, Resume, graph, persistent};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use tnsr::{
    parameters::NamedParameters,
    ptx::{
        mixed::MixedOptions,
        resident::{AdamGroup, AdamMoments, ResidentAdam},
    },
    tensor::ValueDType,
    tile::MatMulPrecision,
};
use tnsr_lm::Decoder as RotaryDecoder;

pub(super) fn update(
    model: &RotaryDecoder,
    batch: &Batch,
    args: &Options,
    resume: Resume<'_>,
) -> Result<(usize, Option<NamedParameters>)> {
    let width = batch.width.next_multiple_of(64);
    ensure!(
        width <= model.config().max_sequence,
        "CUDA GRPO needs room for padding to a multiple of 64"
    );
    let (graph, root) = graph(model, width, ValueDType::BF16, args)?;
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
    adam.begin_step()?;
    let mut exec = adam.mixed_executor_with_options(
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
    for epoch in 1..=args.epochs {
        adam.begin_step()?;
        let mut loss = 0.;
        for (values, indices) in batch.rows(width, args.beta) {
            adam.accumulate_mixed(&mut exec, &graph, values, indices)?;
            loss += exec.read(root)?[0];
        }
        ensure!(loss.is_finite(), "nonfinite GRPO loss");
        let step = adam.step(1.)?;
        ensure!(
            step.timestep == resume.step + usize::from(epoch),
            "GRPO Adam timestep mismatch"
        );
        ensure!(step.gradient_norm.is_finite(), "nonfinite GRPO gradient");
        println!(
            "{}",
            json!({"epoch":epoch,"loss":loss,"gradient_norm":step.gradient_norm})
        );
    }
    exec.synchronize()?;
    if !args.persistent {
        return Ok((width, None));
    }
    let mut moments = adam.moments()?;
    let archive = persistent::snapshot(model, |id| {
        let state = moments.remove(&id).context("missing CUDA Adam state")?;
        Ok((state.first, state.second))
    })?;
    Ok((width, Some(archive)))
}
