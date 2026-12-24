//! One on-policy batch, optionally replayed for a small number of clipped updates.
mod batch;
#[cfg(feature = "cuda")]
mod gpu;
mod persistent;
mod profile;
#[cfg(test)]
mod tests;
#[cfg(feature = "cuda")]
mod worker;

#[cfg(test)]
use super::load;
use super::{State, dataset};
use anyhow::{Context, Result, ensure};
use batch::Batch;
use clap::Args;
use persistent::Resume;
pub use persistent::import_grpo;
use serde_json::json;
use std::{collections::HashMap, path::PathBuf};
use tnsr::{
    Executor, SimpleExecutor,
    graph::{GradientOptions, TensorGraph, WithGrad},
    nn,
    optimizer::Adam,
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
    #[cfg(feature = "cuda")]
    /// Process JSONL batches from stdin while retaining model, Adam and active CUDA graph.
    #[arg(long,requires_all = ["persistent","cuda"])]
    worker: bool,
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
) -> Result<Option<tnsr_io::Snapshot>> {
    let (graph, root) = graph(model, batch.width, ValueDType::F32, args)?;
    profile::mark("graph");
    let mut adam = Adam::new(args.lr);
    if resume.step > 0 {
        adam.restore_moments(resume.step, resume.moments)?;
    }
    profile::mark("optimizer_setup");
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
        profile::mark("accumulate");
        ensure!(
            sum.len() == model.parameters().iter().count(),
            "missing decoder gradients"
        );
        // Reduce in stable model-name order for bit-exact cold restart metrics.
        let norm = model
            .parameters()
            .iter()
            .map(|(_, p)| sum.get(&p.parameter.id()).context("missing GRPO gradient"))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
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
        profile::mark("step");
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
    let archive = persistent::snapshot(model, |id| {
        let (m, v) = adam.moments(id).context("missing CPU Adam state")?;
        Ok((m.to_vec(), v.to_vec()))
    })?;
    profile::mark("snapshot");
    Ok(Some(archive))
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
    #[cfg(feature = "cuda")]
    if args.worker {
        ensure!(
            args.cuda && args.persistent,
            "worker requires CUDA and persistent Adam"
        );
        return worker::serve(args, std::io::stdin().lock(), std::io::stdout());
    }
    let timing = profile::start();
    let mut session = Session::load(&args)?;
    if session.update(&args, false)?.is_some() {
        timing.finish(session.parent.step);
    }
    Ok(())
}

struct Session {
    // Device optimizer and graph may refer to shared model parameters.
    #[cfg(feature = "cuda")]
    gpu: Option<gpu::Session>,
    model: RotaryDecoder,
    parent: State,
    identity: Option<tnsr_io::Identity>,
    initial_hash: String,
    initial_optimizer: Option<tnsr_io::Snapshot>,
}

impl Session {
    fn load(args: &Options) -> Result<Self> {
        ensure!(!args.output.try_exists()?, "output already exists");
        let initial = persistent::read_parent(&args.checkpoint)?;
        Ok(Self {
            #[cfg(feature = "cuda")]
            gpu: None,
            model: initial.model,
            parent: initial.state,
            identity: None,
            initial_hash: initial.model_hash,
            initial_optimizer: initial.optimizer,
        })
    }

    // The caller discards this session on any failure, including after a
    // device update whose checkpoint could not be atomically published.
    fn update(&mut self, args: &Options, require_active: bool) -> Result<Option<(usize, bool)>> {
        ensure!(!args.output.try_exists()?, "output already exists");
        let parent = &self.parent;
        let model = &self.model;
        let existing = self.identity.as_ref();
        let parent_hash = if let Some(identity) = existing {
            ensure!(
                &persistent::verify(&args.checkpoint)? == identity,
                "worker checkpoint is not the previously published policy"
            );
            &identity.model_sha256
        } else {
            &self.initial_hash
        };
        dataset::check_tokenizer(
            &args.tokenizer,
            &parent.tokenizer_sha256,
            model.config().vocab,
        )?;
        profile::mark("load");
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
        profile::mark("batch");
        let resume = if existing.is_some() {
            // The optimizer already owns this exact checkpoint's moments.
            None
        } else {
            Some(persistent::resume(
                model,
                parent,
                args,
                cuda,
                self.initial_optimizer.take(),
            )?)
        };
        profile::mark("resume");
        if responses == 0 {
            ensure!(
                !require_active,
                "worker requires a batch with at least one eligible group"
            );
            return Ok(None);
        }
        let epochs = usize::from(args.epochs);
        let previous_step = resume.as_ref().map_or(parent.step, |state| state.step);
        let step = previous_step
            .checked_add(epochs)
            .context("GRPO timestep overflow")?;
        ensure!(
            i32::try_from(step).is_ok(),
            "GRPO timestep exceeds Adam limit"
        );
        let continuing = previous_step > 0;
        let (width, moments, reused) = if cuda {
            #[cfg(feature = "cuda")]
            {
                if let Some(resume) = resume {
                    self.gpu = Some(gpu::Session::new(model, args, resume)?);
                }
                self.gpu
                    .as_mut()
                    .context("missing CUDA GRPO optimizer")?
                    .update(model, &batch, args)?
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!()
        } else {
            (
                batch.width,
                cpu(
                    model,
                    &batch,
                    args,
                    resume.context("missing CPU optimizer state")?,
                )?,
                false,
            )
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
                "parent_weights_sha256":parent_hash
            }),
            optimizer: persistent::settings(cuda, args.persistent),
            dataset_sha256: hash,
            training_seconds: None,
            version: parent.version,
            tokenizer_sha256: parent.tokenizer_sha256.clone(),
            split_sha256: parent.split_sha256.clone(),
            sequence: parent.sequence,
            seed: parent.seed,
        };
        self.identity = Some(persistent::publish(&args.output, model, &state, moments)?);
        self.parent = state;
        profile::mark("publish");
        Ok(Some((width, reused)))
    }
}
