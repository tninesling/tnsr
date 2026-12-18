//! CUDA training for an editor that reconstructs a missing span of Rust.
mod checkpoint;
mod corpus;
mod evaluation;
use anyhow::{Context, Result, ensure};
use clap::Args;
use corpus::{Corpus, LEN, VOCAB};
pub use evaluation::{fill, score};
use std::{fs, path::PathBuf, time::Instant};
use tnsr::{
    graph::{GradientOptions, TensorGraph},
    nn::{Gpt, GptConfig},
    ptx::{
        PtxReductionMode,
        resident::{AdamGroup, ResidentAdam},
    },
    tensor::{Input, TensorExpr},
};

#[derive(Args)]
pub struct Options {
    #[arg(long, default_value = "data/rust-source-v1")]
    corpus: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    resume: Option<PathBuf>,
    #[arg(long, default_value_t = 8)]
    batch: usize,
    #[arg(long, default_value_t = 1000)]
    steps: usize,
    #[arg(long, default_value_t = 0.0003)]
    lr: f32,
    #[arg(long, default_value_t = 5000)]
    interval: usize,
    #[arg(long, default_value_t = 54000)]
    seconds: u64,
    /// Stop after this many consecutive validations without improvement.
    #[arg(long, default_value_t = 10)]
    patience: usize,
}

fn model() -> Gpt {
    Gpt::new(GptConfig {
        vocab_size: VOCAB,
        max_sequence_length: LEN,
        embed_dim: 512,
        num_heads: 8,
        feed_forward_dim: 2048,
        num_layers: 8,
        layer_norm_epsilon: 1e-5,
    })
}

fn rate(step: usize, total: usize, peak: f32) -> f32 {
    let warmup = (total / 10).clamp(1, 2000);
    if step <= warmup {
        return peak * step as f32 / warmup as f32;
    }
    let progress = (step - warmup) as f32 / (total - warmup) as f32;
    peak * (0.55 + 0.45 * (std::f32::consts::PI * progress).cos())
}

pub fn run(args: Options) -> Result<()> {
    let start = Instant::now();
    ensure!(
        (1..=32).contains(&args.batch)
            && args.steps > 0
            && args.interval > 0
            && args.seconds > 0
            && args.patience > 0
            && args.lr.is_finite()
            && args.lr > 0.,
        "invalid run settings"
    );
    let train = Corpus::read(&args.corpus.join("train.bin"))?;
    let valid = Corpus::read(&args.corpus.join("valid.bin"))?;
    let corpus = [train.fingerprint(), valid.fingerprint()];
    let (gpt, offset, restore) = if let Some(path) = &args.resume {
        let (gpt, state, moments) = checkpoint::load(path)?;
        ensure!(
            corpus == state.corpus,
            "training or validation corpus changed"
        );
        ensure!(
            args.batch == state.batch
                && args.lr == state.lr
                && args.steps == state.steps
                && state.step < args.steps,
            "resume requires matching batch, lr and total steps and an unfinished checkpoint"
        );
        (gpt, state.step, Some(moments))
    } else {
        (model(), 0, None)
    };
    fs::create_dir(&args.output).context("create fresh run directory")?;
    let parameters: Vec<_> = gpt
        .named_parameters()
        .into_iter()
        .map(|(_, p)| (p, 0))
        .collect();
    let count: usize = parameters
        .iter()
        .map(|(p, _)| p.shape().iter().product::<usize>())
        .sum();
    println!(
        "parameters={count} batch={} context={LEN} steps={} offset={offset} peak_lr={} seconds={}",
        args.batch, args.steps, args.lr, args.seconds
    );
    let mut group = AdamGroup::new(args.lr);
    group.beta2 = 0.95;
    let mut adam = ResidentAdam::new_with_graph_replay(parameters, vec![group])?;
    if let Some(moments) = restore {
        adam.restore_moments(offset, &moments)?;
    }
    let mut exec = adam.executor_with_reduction_mode(PtxReductionMode::DeterministicTree)?;
    let input = |name| Input::new(name, vec![args.batch, LEN]);
    let weights = TensorExpr::from(input("weights"));
    let nll = gpt
        .forward(input("tokens"))
        .indexed_cross_entropy(input("targets"));
    let loss =
        (nll * weights.clone()).reduce_sum(1).reduce_sum(0) / weights.reduce_sum(1).reduce_sum(0);
    let mut graph = TensorGraph::new();
    let node = graph.add_expr(&loss, false);
    let graph = graph.with_gradients_with_options(
        node,
        GradientOptions {
            compact_softmax: true,
        },
    );
    let mut batch_loss = |data: &Corpus,
                          seed: u64,
                          validation: bool,
                          adam: &mut ResidentAdam|
     -> Result<(f32, f32, bool)> {
        let feeds = data.batch(args.batch, seed, validation)?;
        let weight = feeds["weights"].iter().sum::<f32>();
        adam.begin_step()?;
        adam.accumulate(&mut exec, &graph, feeds)?;
        let loss = exec.get_value(node).context("missing infill loss")?[0];
        ensure!(loss.is_finite(), "nonfinite loss");
        Ok((loss, weight, exec.replay_metrics().active))
    };
    let mut best = f32::INFINITY;
    let mut stale = 0;
    let mut last_log = Instant::now();
    let mut sum = 0.;
    let mut batches = 0;
    let mut retained: Vec<PathBuf> = Vec::new();
    let mut best_path = None;
    for step in offset + 1..=args.steps {
        let lr = rate(step, args.steps, args.lr);
        adam.set_learning_rate(0, lr)?;
        let (loss, _, replay) = batch_loss(&train, step as u64, false, &mut adam)?;
        let status = adam.step(1.)?;
        ensure!(status.timestep == step, "optimizer step mismatch");
        batches += 1;
        sum += loss;
        let stop = step == args.steps
            || start.elapsed().as_secs() >= args.seconds
            || (step % 10 == 0 && args.output.join("STOP").exists());
        let validate = stop || step % args.interval == 0 || step == offset + 100;
        if step == offset + 1 || step % 100 == 0 || validate {
            let speed = (batches * args.batch * LEN) as f64 / last_log.elapsed().as_secs_f64();
            println!(
                "step={step} elapsed_s={:.1} train_loss={:.5} lr={lr:.7} norm={:.3} positions_per_s={speed:.0} replay={replay}",
                start.elapsed().as_secs_f64(),
                sum / batches as f32,
                status.gradient_norm
            );
            sum = 0.;
            batches = 0;
            last_log = Instant::now();
        }
        if !validate {
            continue;
        }
        // Reuse the same captured graph on a fixed held-out set. Validation
        // never calls step. The next begin_step discards its gradients.
        let mut valid_sum = 0.;
        let mut tokens = 0.;
        for seed in 0..32 {
            let (nll, n, _) = batch_loss(&valid, seed, true, &mut adam)?;
            valid_sum += nll * n;
            tokens += n;
        }
        let validation = valid_sum / tokens;
        let name = format!("step-{step:08}");
        let dir = args.output.join(&name);
        let state = checkpoint::State {
            corpus,
            step,
            validation,
            batch: args.batch,
            steps: args.steps,
            lr: args.lr,
        };
        checkpoint::save(&dir, &gpt, &adam, &state)?;
        let publish = |key: &str| -> Result<()> {
            let tmp = args.output.join(format!("{key}.tmp"));
            fs::write(&tmp, format!("{name}\n"))?;
            fs::rename(tmp, args.output.join(key))?;
            Ok(())
        };
        publish("latest")?;
        if validation < best {
            best = validation;
            stale = 0;
            publish("best")?;
            best_path = Some(dir.clone());
        } else {
            stale += 1;
        }
        println!("checkpoint={name} validation_loss={validation:.5} best={best:.5} stale={stale}");
        // Only rotate checkpoints created by this process, after publication.
        retained.push(dir.clone());
        for old in &retained {
            if old != &dir && Some(old) != best_path.as_ref() {
                fs::remove_file(old.join("manifest.json"))?;
                fs::remove_file(old.join("weights.f32"))?;
                fs::remove_dir(old)?;
            }
        }
        retained.retain(|p| p == &dir || Some(p) == best_path.as_ref());
        if stop || stale >= args.patience {
            break;
        }
        last_log = Instant::now();
    }
    println!(
        "finished elapsed_s={:.1} best={best:.5}",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
