use super::{
    Preset, State,
    checkpoint::{restore, save},
    dataset::{Dataset, Row, split_hash},
    load,
    metrics::Metrics,
};
use anyhow::{Result, ensure};
use clap::Args;
use serde_json::{json, to_value};
use std::{collections::HashMap, fs, io::Write, path::PathBuf, time::Instant};
use tnsr::{
    graph::{GradientOptions, TensorGraph},
    nn::RotaryDecoderConfig,
    ptx::{
        mixed::MixedOptions,
        resident::{AdamGroup, ResidentAdam},
    },
    tensor::{IndexTensor, TensorExpr, ValueDType},
    tile::MatMulPrecision,
};
use tnsr_lm::Decoder as RotaryDecoder;

#[derive(Args)]
pub struct Options {
    dataset: PathBuf,
    output: PathBuf,
    /// Additional updates. This command never loops over the corpus.
    #[arg(long)]
    steps: usize,
    #[arg(long, default_value_t = 1)]
    rows_per_update: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Peak learning rate for both AdamW parameter groups.
    #[arg(long, default_value_t = DEFAULT_PEAK)]
    peak_lr: f32,
    /// Warmup and cosine horizon in supervised targets, defaults to the training split.
    /// A longer horizon lets a pilot prefix follow the full run's schedule.
    #[arg(long)]
    schedule_targets: Option<u64>,
    /// Use the 16-layer design. The default is a one-layer smoke model.
    #[arg(long)]
    full: bool,
    /// Study preset with the shared 16,384-token vocabulary.
    #[arg(long, value_enum, conflicts_with = "full")]
    model: Option<Preset>,
    #[command(flatten)]
    attention: tnsr_lm::Attention,
    /// Discard and recompute feed-forward activations during backpropagation.
    #[arg(long)]
    checkpoint_ffn: bool,
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Start a fresh optimizer and schedule from a compatible model checkpoint.
    #[arg(long, conflicts_with = "resume")]
    init_from: Option<PathBuf>,
    /// Also validate and checkpoint every N updates. Always save the last one.
    #[arg(long)]
    interval: Option<usize>,
    /// Absolute update numbers for equal-token comparisons.
    #[arg(long, value_delimiter = ',')]
    checkpoint_steps: Vec<usize>,
    /// Cumulative training time milestones. Stop after crossing the last one.
    #[arg(long, value_delimiter = ',')]
    checkpoint_seconds: Vec<u32>,
    /// Save at active training time milestones and continue until --steps.
    #[arg(long, value_delimiter = ',', conflicts_with = "checkpoint_seconds")]
    snapshot_seconds: Vec<u32>,
    /// Fixed validation prefix, independent of the training cursor.
    #[arg(long, default_value_t = 4)]
    validation_rows: usize,
    /// Report each consecutive group separately, indexed from zero.
    #[arg(long)]
    validation_group_rows: Option<usize>,
    /// Sleep this percentage of the preceding update time between updates.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=100))]
    cooldown_percent: u8,
    /// Evaluate the same validation prefix before the first requested update.
    #[arg(long)]
    validate_initial: bool,
    /// Write per-update and validation metrics as JSONL to a new file.
    #[arg(long)]
    metrics: Option<PathBuf>,
}

const FIM_PREFIX: u32 = 261;
const DEFAULT_PEAK: f32 = 3e-4;

struct Schedule {
    peak: f32,
    total: u64,
}

impl Schedule {
    fn new(peak: f32, schedule_targets: Option<u64>, train_targets: u64) -> Result<Self> {
        ensure!(
            peak.is_finite() && peak > 0.,
            "--peak-lr must be finite and positive"
        );
        let total = schedule_targets.unwrap_or(train_targets);
        ensure!(
            total > 0 && total >= train_targets,
            "--schedule-targets must be positive and at least the training target count ({train_targets})"
        );
        Ok(Self { peak, total })
    }

    fn metadata(&self) -> serde_json::Value {
        json!({
            "name":"cosine", "peak":self.peak, "total":self.total,
            "warmup":self.total.div_ceil(100), "floor_ratio":0.1,
        })
    }

    // JSON stores the f32 peak as an f64. Parsing can change its low bits.
    // Compare and re-save at optimizer precision, keeping other fields exact.
    fn normalize_saved_peak(metadata: &mut serde_json::Value) {
        if let Some(peak) = metadata.get_mut("peak")
            && let Some(value) = peak.as_f64()
        {
            *peak = json!(value as f32);
        }
    }

    fn rate(&self, tokens: u64) -> f32 {
        let warmup = self.total.div_ceil(100);
        if tokens <= warmup {
            return self.peak * tokens as f32 / warmup as f32;
        }
        let progress = (tokens - warmup) as f64 / (self.total - warmup) as f64;
        self.peak * (0.55 + 0.45 * (std::f64::consts::PI * progress).cos() as f32)
    }
}

pub fn run(args: Options) -> Result<()> {
    let stop_at_deadline = !args.checkpoint_seconds.is_empty();
    let milestones = if stop_at_deadline {
        &args.checkpoint_seconds
    } else {
        &args.snapshot_seconds
    };
    let timed = !milestones.is_empty();
    ensure!(
        milestones.iter().all(|&v| v > 0)
            && milestones.windows(2).all(|w| w[0] < w[1])
            && !args.checkpoint_steps.contains(&0),
        "invalid checkpoint milestones"
    );
    let data = Dataset::open(&args.dataset)?;
    let s = data.sequence;
    ensure!(
        s.is_multiple_of(64)
            && args.steps > 0
            && args.rows_per_update > 0
            && args.interval != Some(0),
        "need sequence multiple of 64 and positive update limits"
    );
    let config = if let Some(preset) = args.model {
        let config = preset.config();
        ensure!(
            data.vocab_size == config.vocab,
            "study requires 16384-token vocabulary"
        );
        config
    } else if args.full {
        RotaryDecoderConfig {
            vocab: data.vocab_size,
            ..RotaryDecoderConfig::RUST_126M
        }
    } else {
        RotaryDecoderConfig {
            vocab: data.vocab_size,
            width: 64,
            heads: 1,
            layers: 1,
            hidden: 128,
            max_sequence: s,
            ..RotaryDecoderConfig::RUST_126M
        }
    };
    let schedule = Schedule::new(args.peak_lr, args.schedule_targets, data.train_targets())?;
    let mut optimizer = json!({
        "name":"AdamW", "beta1":0.9, "beta2":0.95, "epsilon":1e-8, "clip":1.0,
        "groups":{"matrix":0.1,"vector":0.0},
    });
    let config = tnsr_lm::ModelConfig {
        base: config,
        attention: args.attention,
    };
    config.parameter_count()?;
    if args.checkpoint_ffn {
        optimizer["checkpoint_ffn"] = json!(true);
    }
    let mut rows = data.iter("train");
    let (mut state, model) = if let Some(path) = &args.resume {
        let (mut st, model) = load(path)?;
        Schedule::normalize_saved_peak(&mut st.schedule);
        ensure!(
            st.dataset_sha256 == data.digest
                && st.tokenizer_sha256 == data.tokenizer_sha256
                && st.sequence == s
                && st.seed == args.seed
                && st.rows_per_update == args.rows_per_update
                && st.optimizer == optimizer
                && st.schedule == schedule.metadata()
                && to_value(model.config())? == to_value(config)?
                && st.step.checked_mul(st.rows_per_update) == Some(st.next_row)
                && st.next_row <= data.rows("train"),
            "resume configuration or data mismatch"
        );
        let mut valid = 0;
        let mut padded = 0;
        for row in rows.by_ref().take(st.next_row) {
            let row = row?;
            valid += row.targets();
            padded += row.padding();
        }
        ensure!(
            st.valid_tokens == valid && st.padded_positions == padded,
            "cursor counters disagree"
        );
        (st, model)
    } else {
        let model = if let Some(path) = &args.init_from {
            let (st, model) = load(path)?;
            ensure!(
                st.tokenizer_sha256 == data.tokenizer_sha256
                    && to_value(model.config().base)? == to_value(config.base)?
                    && model.config().kv_heads() == config.kv_heads(),
                "initial checkpoint tokenizer or model mismatch"
            );
            RotaryDecoder::from_parameters(config, model.parameters().clone())?
        } else {
            RotaryDecoder::new(config, args.seed)?
        };
        (
            State {
                version: super::checkpoint_version(config),
                tokenizer_sha256: data.tokenizer_sha256.clone(),
                dataset_sha256: data.digest.clone(),
                split_sha256: split_hash(),
                sequence: s,
                seed: args.seed,
                step: 0,
                training_seconds: timed.then_some(0.0),
                valid_tokens: 0,
                padded_positions: 0,
                next_row: 0,
                rows_per_update: args.rows_per_update,
                schedule: schedule.metadata(),
                optimizer,
            },
            model,
        )
    };
    ensure!(
        args.steps <= (data.rows("train") - state.next_row) / args.rows_per_update,
        "requested updates exceed remaining rows"
    );
    ensure!(
        timed == state.training_seconds.is_some(),
        "cannot switch time accounting during resume"
    );
    let resumed_at = state.training_seconds.unwrap_or_default();
    let mut deadlines = milestones
        .iter()
        .copied()
        .map(f64::from)
        .filter(|&t| t > resumed_at)
        .peekable();
    ensure!(
        !stop_at_deadline || deadlines.peek().is_some(),
        "training time budget exhausted"
    );
    let last = state.step + args.steps;
    fs::create_dir_all(&args.output)?;
    ensure!(
        !args.output.join(format!("step-{last}")).try_exists()?,
        "checkpoint already exists"
    );
    let validation: Vec<_> = data
        .iter("validation")
        .take(args.validation_rows)
        .collect::<Result<_>>()?;
    ensure!(
        !args.validate_initial || !validation.is_empty(),
        "no validation rows"
    );
    let group_size = args
        .validation_group_rows
        .unwrap_or(validation.len().max(1));
    ensure!(
        group_size > 0 && validation.len().is_multiple_of(group_size),
        "validation groups must be nonempty and evenly divide the validation rows"
    );
    let mut report = args.metrics.map(fs::File::create_new).transpose()?;
    let input = |name| IndexTensor::input(name, vec![1, s]);
    let loss = model.weighted_loss(
        input("tokens"),
        input("targets"),
        TensorExpr::input("weights", vec![1, s]),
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
    let graph = if args.checkpoint_ffn {
        let (graph, info) = model.checkpoint_ffn(graph)?;
        eprintln!(
            "checkpoint_ffn recomputed_nodes={} redirected_edges={}",
            info.recomputed_nodes, info.redirected_edges
        );
        graph
    } else {
        graph
    };
    let mut adam = ResidentAdam::new_adamw_with_graph_replay(
        model
            .parameters()
            .iter()
            .map(|(_, p)| {
                (
                    p.parameter.clone(),
                    usize::from(p.parameter.shape().len() == 1),
                )
            })
            .collect(),
        [0.1, 0.]
            .map(|weight_decay| AdamGroup {
                weight_decay,
                beta2: 0.95,
                ..AdamGroup::new(schedule.peak)
            })
            .to_vec(),
    )?;
    adam.set_update_batch_size(8)?;
    if let Some(path) = &args.resume {
        restore(path, state.step, &model, &mut adam)?;
    }
    adam.begin_step()?;
    let mut exec = adam.mixed_executor_with_options(
        &graph,
        MatMulPrecision::Tf32x3,
        MixedOptions {
            streaming_attention_layers: config.effective_layers()?,
            swiglu_pair_fusion: true,
            incremental_allocation_reuse: true,
            direct_master_bindings: true,
            ..Default::default()
        },
    )?;
    let accumulate = |adam: &mut ResidentAdam,
                      exec: &mut tnsr::ptx::mixed::MixedExecutor,
                      batch: &[Row],
                      total: u64|
     -> Result<Metrics> {
        ensure!(total > 0, "no supervised targets");
        adam.begin_step()?;
        let mut metrics = Metrics::default();
        for row in batch {
            for (tokens, targets, weights) in row.segments(total) {
                let infill = tokens.contains(&FIM_PREFIX);
                let targets_in_segment = weights.iter().filter(|&&x| x > 0.).count() as u64;
                adam.accumulate_mixed(
                    exec,
                    &graph,
                    HashMap::from([("weights".into(), weights)]),
                    HashMap::from([("tokens".into(), tokens), ("targets".into(), targets)]),
                )?;
                metrics.add(infill, s, targets_in_segment, exec.read(output)?[0], total);
            }
        }
        ensure!(metrics.loss().is_finite(), "nonfinite loss");
        Ok(metrics)
    };
    // At each update boundary, finish any checkpoint and validation work
    // before reading the next batch. Never advance the cursor for validation.
    let first = state.step;
    loop {
        let mut crossed = false;
        while deadlines
            .peek()
            .is_some_and(|&t| state.training_seconds.unwrap_or_default() >= t)
        {
            crossed = true;
            deadlines.next();
        }
        let done = state.step == last || (stop_at_deadline && deadlines.peek().is_none());
        let checkpoint = state.step > first
            && (done
                || crossed
                || args.checkpoint_steps.contains(&state.step)
                || args.interval.is_some_and(|k| state.step.is_multiple_of(k)));
        if checkpoint {
            save(&args.output, &state, &model, &adam)?;
        }
        if !validation.is_empty() && (checkpoint || (state.step == first && args.validate_initial))
        {
            // The following begin_step discards all validation gradients.
            for (group, rows) in validation.chunks(group_size).enumerate() {
                let started = Instant::now();
                let count = rows.iter().map(Row::targets).sum();
                let val = accumulate(&mut adam, &mut exec, rows, count)?;
                println!(
                    "validation_targets={count} loss={:.8} step={}",
                    val.loss(),
                    state.step
                );
                if let Some(out) = &mut report {
                    let mut record =
                        val.record("validation", state.step, started.elapsed().as_secs_f64());
                    if args.validation_group_rows.is_some() {
                        record["group"] = json!(group);
                    }
                    writeln!(out, "{record}")?;
                }
            }
        }
        if done {
            break;
        }
        if timed && state.step == first {
            exec.synchronize()?;
        }
        let started = Instant::now();
        let batch: Vec<_> = rows
            .by_ref()
            .take(args.rows_per_update)
            .collect::<Result<_>>()?;
        ensure!(batch.len() == args.rows_per_update, "short batch");
        let n = batch.iter().map(Row::targets).sum();
        let lr = schedule.rate(state.valid_tokens + n);
        adam.set_learning_rate(0, lr)?;
        adam.set_learning_rate(1, lr)?;
        let metrics = accumulate(&mut adam, &mut exec, &batch, n)?;
        let loss = metrics.loss();
        let update = adam.step(1.)?;
        if timed || args.cooldown_percent > 0 {
            exec.synchronize()?;
        }
        let duration = started.elapsed();
        let elapsed = duration.as_secs_f64();
        if args.cooldown_percent > 0 {
            std::thread::sleep(duration.mul_f64(f64::from(args.cooldown_percent) / 100.0));
        }
        if let Some(seconds) = &mut state.training_seconds {
            *seconds += elapsed;
        }
        state.step += 1;
        ensure!(
            state.step == update.timestep && update.gradient_norm.is_finite(),
            "invalid update"
        );
        state.valid_tokens += n;
        state.padded_positions += batch.iter().map(Row::padding).sum::<u64>();
        state.next_row += batch.len();
        println!(
            "step={} valid_tokens={} loss={loss:.8} lr={lr:.8} grad_norm={:.8}",
            state.step, state.valid_tokens, update.gradient_norm
        );
        if let Some(out) = &mut report {
            let mut record = metrics.record("train", state.step, elapsed);
            record["learning_rate"] = json!(lr);
            record["gradient_norm"] = json!(update.gradient_norm);
            record["valid_tokens"] = json!(state.valid_tokens);
            writeln!(out, "{record}")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Command};
    use clap::Parser;

    fn parse(extra: &[&str]) -> Options {
        let cli = Cli::try_parse_from(
            ["rust_agent", "train", "data", "output", "--steps", "1"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .unwrap();
        let Command::Train(args) = cli.command else {
            panic!("expected train")
        };
        *args
    }

    #[test]
    fn snapshots_do_not_set_a_stop_deadline() {
        let args = parse(&["--snapshot-seconds", "10,20"]);
        assert_eq!(args.snapshot_seconds, [10, 20]);
        assert!(args.checkpoint_seconds.is_empty());
        assert!(
            Cli::try_parse_from([
                "rust_agent",
                "train",
                "data",
                "output",
                "--steps",
                "1",
                "--snapshot-seconds",
                "5",
                "--checkpoint-seconds",
                "10"
            ])
            .is_err()
        );
    }

    #[test]
    fn default_schedule_matches_existing_checkpoints() -> Result<()> {
        let args = parse(&[]);
        let schedule = Schedule::new(args.peak_lr, args.schedule_targets, 1000)?;
        assert_eq!(
            schedule.metadata(),
            json!({
                "name":"cosine", "peak":3e-4_f32, "total":1000,
                "warmup":10, "floor_ratio":0.1,
            })
        );
        for (tokens, fraction) in [(5, 0.5), (10, 1.), (505, 0.55), (1000, 0.1)] {
            assert!((schedule.rate(tokens) / DEFAULT_PEAK - fraction).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn prefix_follows_full_schedule_and_binds_resume_options() -> Result<()> {
        let args = parse(&["--peak-lr", "1e-4", "--schedule-targets", "10001"]);
        let prefix = Schedule::new(args.peak_lr, args.schedule_targets, 1000)?;
        let full = Schedule::new(1e-4, None, 10001)?;
        assert_eq!(prefix.metadata(), full.metadata());
        assert_eq!(prefix.metadata()["warmup"], 101);
        for tokens in [1, 101, 500, 1000] {
            assert_eq!(prefix.rate(tokens).to_bits(), full.rate(tokens).to_bits());
        }
        for i in 1..=300 {
            let peak = i as f32 / 1_000_000.;
            let schedule = Schedule::new(peak, Some(10001), 1000)?;
            let mut saved: serde_json::Value =
                serde_json::from_slice(&serde_json::to_vec_pretty(&schedule.metadata())?)?;
            Schedule::normalize_saved_peak(&mut saved);
            assert_eq!(saved, schedule.metadata());
            assert_ne!(
                saved,
                Schedule::new(peak.next_up(), Some(10001), 1000)?.metadata()
            );
            assert_ne!(saved, Schedule::new(peak, None, 1000)?.metadata());
        }
        Ok(())
    }

    #[test]
    fn invalid_schedule_parameters_are_rejected() {
        for peak in [0., -1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(Schedule::new(peak, None, 10).is_err());
        }
        for targets in [0, 9] {
            assert!(Schedule::new(DEFAULT_PEAK, Some(targets), 10).is_err());
        }
        assert!(Schedule::new(DEFAULT_PEAK, Some(10), 10).is_ok());
    }
}
