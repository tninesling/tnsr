//! One on-policy batch, optionally replayed for a small number of clipped updates.
mod batch;
#[cfg(feature = "cuda")]
mod gpu;
mod persistent;
#[cfg(test)]
mod tests;

use super::{State, dataset, load};
use anyhow::{Context, Result, ensure};
use batch::Batch;
use clap::Args;
use persistent::Resume;
use serde_json::json;
use std::{collections::HashMap, path::PathBuf};
use tnsr::{
    Executor, SimpleExecutor,
    graph::{GradientOptions, TensorGraph, WithGrad},
    nn,
    optimizer::Adam,
    parameters::NamedParameters,
    tensor::{IndexTensor, TensorExpr, ValueDType},
};
use tnsr_lm::Decoder as RotaryDecoder;

type Tensor = TensorExpr<f32>;
type Graph = TensorGraph<f32, WithGrad>;

#[derive(Args)]
pub struct Options {
    checkpoint: PathBuf,
    tokenizer: PathBuf,
    /// JSONL, one prompt group per line. Stop actions must include their log probabilities.
    groups: PathBuf,
    /// Fresh checkpoint directory for the next rollout.
    output: PathBuf,
    /// Carry Adam moments and step across GRPO batches on the same backend.
    #[arg(long)]
    persistent: bool,
    #[arg(long, default_value_t = 1e-6)]
    lr: f32,
    #[arg(long, default_value_t = 0.2)]
    clip: f32,
    /// Positive values require aligned reference log probabilities.
    #[arg(long, default_value_t = 0.)]
    beta: f32,
    /// Optimizer steps on this fixed batch. Sample again after this command.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=8))]
    epochs: u8,
    #[cfg(feature = "cuda")]
    /// Use resident mixed precision CUDA training instead of reference FP32 CPU.
    #[arg(long)]
    cuda: bool,
}

fn objective(logp: Tensor, clip: f32, beta: f32) -> Tensor {
    let shape = logp.shape().clone();
    let input = |name| Tensor::input(name, shape.clone());
    let weight = input("weight");
    // Prompt and right-padding never enter a ratio or KL estimate.
    let current = logp.mask(weight.clone().gt(0.));
    let ratio = (current.clone() - input("old")).exp();
    let adv = input("advantage");
    let mut loss = -nn::minimum(
        ratio.clone() * adv.clone(),
        nn::clamp(ratio, 1. - clip, 1. + clip) * adv,
    );
    if beta > 0. {
        let delta = input("reference") - current;
        loss = loss + (delta.clone().exp() - delta - 1.) * beta;
    }
    (loss * weight)
        .reshape(vec![shape.iter().product()])
        .reduce_sum(0)
}

fn graph(
    model: &RotaryDecoder,
    s: usize,
    precision: ValueDType,
    args: &Options,
) -> Result<(Graph, petgraph::graph::NodeIndex)> {
    let input = |name| IndexTensor::input(name, vec![1, s]);
    let logits =
        model.forward(input("tokens"), precision)? * Tensor::input("inv_temperature", vec![]);
    let logp = -logits.indexed_cross_entropy_indices(input("targets"));
    let loss = objective(logp, args.clip, args.beta);
    let mut graph = TensorGraph::new();
    let root = graph.add_expr(&loss, false);
    Ok((
        graph.with_gradients_with_options(
            root,
            GradientOptions {
                compact_softmax: true,
            },
        ),
        root,
    ))
}

fn cpu(
    model: &RotaryDecoder,
    batch: &Batch,
    args: &Options,
    resume: Resume<'_>,
) -> Result<Option<NamedParameters>> {
    let (graph, root) = graph(model, batch.width, ValueDType::F32, args)?;
    let mut adam = Adam::new(args.lr);
    if resume.step > 0 {
        adam.restore_moments(resume.step, resume.moments)?;
    }
    for epoch in 1..=args.epochs {
        let mut sum = HashMap::<usize, Vec<f32>>::new();
        let mut loss = 0.;
        for (values, indices) in batch.rows(batch.width, args.beta) {
            let mut cpu = SimpleExecutor::new();
            cpu.execute_with_indices(&graph, values, indices)?;
            loss += cpu.get_value(root).context("missing GRPO loss")?[0];
            for (id, g) in cpu.get_gradients(&graph) {
                let acc = sum.entry(id).or_insert_with(|| vec![0.; g.len()]);
                for (x, y) in acc.iter_mut().zip(g) {
                    *x += y;
                }
            }
        }
        ensure!(
            sum.len() == model.parameters().iter().count(),
            "missing decoder gradients"
        );
        let norm = sum
            .values()
            .flatten()
            .map(|&g| f64::from(g).powi(2))
            .sum::<f64>()
            .sqrt();
        ensure!(
            loss.is_finite() && norm.is_finite(),
            "nonfinite GRPO loss or gradient"
        );
        if norm > 1. {
            for g in sum.values_mut().flatten() {
                *g = (f64::from(*g) / norm) as f32;
            }
        }
        adam.step(&graph, &sum);
        println!(
            "{}",
            json!({"epoch":epoch,"loss":loss,"gradient_norm":norm})
        );
    }
    if !args.persistent {
        return Ok(None);
    }
    ensure!(
        adam.timestep() == resume.step + usize::from(args.epochs),
        "GRPO Adam timestep mismatch"
    );
    persistent::snapshot(model, |id| {
        let (m, v) = adam.moments(id).context("missing CPU Adam state")?;
        Ok((m.to_vec(), v.to_vec()))
    })
    .map(Some)
}

pub fn run(args: Options) -> Result<()> {
    ensure!(
        args.lr.is_finite()
            && args.lr > 0.
            && args.clip > 0.
            && args.clip < 1.
            && args.beta.is_finite()
            && args.beta >= 0.,
        "invalid learning rate, clip or beta"
    );
    ensure!(!args.output.try_exists()?, "output already exists");
    let (parent, model) = load(&args.checkpoint)?;
    dataset::check_tokenizer(
        &args.tokenizer,
        &parent.tokenizer_sha256,
        model.config().vocab,
    )?;
    let hash = dataset::sha256(&args.groups)?;
    let batch = Batch::read(
        &args.groups,
        parent.sequence,
        model.config().vocab,
        args.beta,
    )?;
    ensure!(
        dataset::sha256(&args.groups)? == hash,
        "groups changed while reading"
    );
    let responses: usize = batch.groups.iter().map(|g| g.candidates.len()).sum();
    let tokens: usize = batch
        .groups
        .iter()
        .flat_map(|g| &g.candidates)
        .map(|c| c.response_ids.len())
        .sum();
    println!(
        "{}",
        json!({"active_groups":batch.groups.len(),"tied_groups":batch.tied,"responses":responses,"response_tokens":tokens})
    );
    #[cfg(feature = "cuda")]
    let cuda = args.cuda;
    #[cfg(not(feature = "cuda"))]
    let cuda = false;
    let resume = persistent::resume(&model, &parent, &args, cuda)?;
    if responses == 0 {
        return Ok(());
    }
    let epochs = usize::from(args.epochs);
    let step = resume
        .step
        .checked_add(epochs)
        .context("GRPO timestep overflow")?;
    ensure!(
        i32::try_from(step).is_ok(),
        "GRPO timestep exceeds Adam limit"
    );
    let continuing = resume.step > 0;
    let (width, moments) = if cuda {
        #[cfg(feature = "cuda")]
        {
            gpu::update(&model, &batch, &args, resume)?
        }
        #[cfg(not(feature = "cuda"))]
        unreachable!()
    } else {
        (batch.width, cpu(&model, &batch, &args, resume)?)
    };
    // A rollout can have a different number of active groups every time.
    // Keep lifetime counts explicitly, never infer the cursor from batch size.
    let previous = |value| if continuing { value } else { 0 };
    let add = |base: u64, count: usize| -> Result<u64> {
        previous(base)
            .checked_add(u64::try_from(
                count.checked_mul(epochs).context("GRPO count overflow")?,
            )?)
            .context("GRPO cumulative count overflow")
    };
    let state = State {
        step,
        next_row: usize::try_from(add(u64::try_from(parent.next_row)?, responses)?)?,
        valid_tokens: add(parent.valid_tokens, tokens)?,
        padded_positions: add(parent.padded_positions, batch.padding(width))?,
        rows_per_update: responses,
        schedule: json!({
            "name":"grpo","clip":args.clip,"beta":args.beta,"lr":args.lr,
            "parent_step":parent.step,
            "parent_weights_sha256":dataset::sha256(&args.checkpoint.join("model/weights.f32"))?
        }),
        optimizer: persistent::settings(cuda, args.persistent),
        dataset_sha256: hash,
        training_seconds: None,
        ..parent
    };
    persistent::publish(&args.output, &model, &state, moments)
}
