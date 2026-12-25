use super::{
    Preset, State,
    checkpoint::{resume, save},
    dataset::{Dataset, Row, split_hash},
    load,
    optimizer::OptimizerArgs,
};
use anyhow::{Result, ensure};
use clap::Args;
use serde_json::{json, to_value};
use std::{fs, io::Write, path::PathBuf, time::Instant};
use tnsr::nn::RotaryDecoderConfig;
use tnsr::training::{CheckpointPolicy, TokenCosineSchedule, TrainingProgress, TrainingSession};
mod execution;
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
    #[command(flatten)]
    optimizer: OptimizerArgs,
    /// Peak learning rate shared by matrix and vector groups.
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
    #[command(flatten)]
    activation: tnsr_lm::ActivationPolicy,
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Start a fresh optimizer and schedule from a compatible model checkpoint.
    #[arg(long, conflicts_with = "resume")]
    init_from: Option<PathBuf>,
    /// Overlap disk publication with further work. Holds one detached host snapshot.
    #[arg(long)]
    async_checkpoint: bool,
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

const DEFAULT_PEAK: f32 = 3e-4;

fn make_schedule(
    peak: f32,
    schedule_targets: Option<u64>,
    train_targets: u64,
) -> Result<TokenCosineSchedule> {
    let total = schedule_targets.unwrap_or(train_targets);
    ensure!(
        total >= train_targets,
        "--schedule-targets must be at least the training target count ({train_targets})"
    );
    TokenCosineSchedule::new(peak, total)
}

fn metadata(schedule: TokenCosineSchedule) -> serde_json::Value {
    json!({
        "name":"cosine", "peak":schedule.peak(), "total":schedule.total(),
        "warmup":schedule.warmup(), "floor_ratio":0.1,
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

pub fn run(args: Options) -> Result<()> {
    let optimizer = args.optimizer.settings(args.activation)?;
    let stop_at_deadline = !args.checkpoint_seconds.is_empty();
    let milestones = if stop_at_deadline {
        &args.checkpoint_seconds
    } else {
        &args.snapshot_seconds
    };
    let timed = !milestones.is_empty();
    let checkpoints = CheckpointPolicy {
        interval: args.interval,
        steps: &args.checkpoint_steps,
        seconds: milestones,
        stop_at_deadline,
    };
    checkpoints.validate()?;
    let data = Dataset::open(&args.dataset)?;
    let s = data.sequence;
    let buckets = optimizer.buckets(s)?;
    ensure!(
        optimizer
            .microbatch_rows
            .get()
            .checked_mul(s)
            .and_then(|n| n.checked_mul(data.vocab_size))
            .is_some_and(|n| u32::try_from(n).is_ok()),
        "microbatch logits exceed device index range"
    );
    ensure!(
        s.is_multiple_of(64) && args.steps > 0 && args.rows_per_update > 0,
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
    let schedule = make_schedule(args.peak_lr, args.schedule_targets, data.train_targets())?;
    let config = tnsr_lm::ModelConfig {
        base: config,
        attention: args.attention,
    };
    config.parameter_count()?;
    args.activation.validate(config.effective_layers()?)?;
    let mut rows = data.iter("train");
    let (mut state, model, moments) = if let Some(path) = &args.resume {
        let (mut st, model, moments) = resume(path)?;
        normalize_saved_peak(&mut st.schedule);
        optimizer.check_resume(&mut st.optimizer)?;
        ensure!(
            st.dataset_sha256 == data.digest
                && st.tokenizer_sha256 == data.tokenizer_sha256
                && st.sequence == s
                && st.seed == args.seed
                && st.rows_per_update == args.rows_per_update
                && st.schedule == metadata(schedule)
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
        (st, model, Some(moments))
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
                schedule: metadata(schedule),
                optimizer: optimizer.metadata(),
            },
            model,
            None,
        )
    };
    ensure!(
        args.steps <= (data.rows("train") - state.next_row) / args.rows_per_update,
        "requested updates exceed remaining rows"
    );
    let mut session = TrainingSession::new(
        schedule,
        TrainingProgress {
            step: state.step,
            training_seconds: state.training_seconds,
            valid_tokens: state.valid_tokens,
        },
        args.steps,
        checkpoints,
    )?;
    let last = session.last_step();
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
    let width = optimizer.microbatch_rows;
    let mut adam = optimizer.create(&model, schedule.peak())?;
    adam.set_update_batch_size(8)?;
    if let Some(moments) = moments {
        moments.restore(state.step, &mut adam)?;
    }
    adam.begin_step()?;
    let mut plans = execution::Plans::new(
        &adam,
        &model,
        args.activation,
        buckets,
        width,
        optimizer.execution,
    )?;
    // Snapshot before reading the next batch. Validation never advances the cursor.
    let mut writer = tnsr::training::checkpoint::CheckpointWriter::default();
    let first = state.step;
    loop {
        let checkpoint = session.checkpoint_due();
        if checkpoint {
            save(
                &args.output,
                &state,
                &model,
                &adam,
                args.async_checkpoint.then_some(&mut writer),
            )?;
        }
        if !validation.is_empty() && (checkpoint || (state.step == first && args.validate_initial))
        {
            // The next begin_step discards any gradients from the legacy validation path.
            for (group, rows) in validation.chunks(group_size).enumerate() {
                let started = Instant::now();
                let count = rows.iter().map(Row::targets).sum();
                let val = plans.run(&mut adam, rows, count, execution::Pass::Validate)?;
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
        writer.poll()?;
        if session.done() {
            writer.finish()?;
            break;
        }
        if timed && state.step == first {
            plans.synchronize()?;
        }
        let started = Instant::now();
        let batch: Vec<_> = rows
            .by_ref()
            .take(args.rows_per_update)
            .collect::<Result<_>>()?;
        ensure!(batch.len() == args.rows_per_update, "short batch");
        let n = batch.iter().map(Row::targets).sum();
        let lr = session.next_rate(n)?;
        adam.set_learning_rate(0, lr)?;
        adam.set_learning_rate(1, lr)?;
        let metrics = plans.run(&mut adam, &batch, n, execution::Pass::Train)?;
        let loss = metrics.loss();
        let update = adam.step(1.)?;
        if timed || args.cooldown_percent > 0 {
            plans.synchronize()?;
        }
        let duration = started.elapsed();
        let elapsed = duration.as_secs_f64();
        if args.cooldown_percent > 0 {
            std::thread::sleep(duration.mul_f64(f64::from(args.cooldown_percent) / 100.0));
        }
        ensure!(
            state.step + 1 == update.timestep && update.gradient_norm.is_finite(),
            "invalid update"
        );
        session.advance(n, elapsed)?;
        let progress = session.progress();
        state.step = progress.step;
        state.training_seconds = progress.training_seconds;
        state.valid_tokens = progress.valid_tokens;
        state.padded_positions += batch.iter().map(Row::padding).sum::<u64>();
        state.next_row += batch.len();
        println!(
            "step={} valid_tokens={} loss={loss:.8} lr={lr:.8} grad_norm={:.8}",
            state.step, state.valid_tokens, update.gradient_norm
        );
        if let Some(out) = &mut report {
            let mut record = metrics.record("train", state.step, elapsed);
            if let Some(plans) = plans.startup.take() {
                record["execution_plans"] = plans;
            }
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
    fn execution_options_compose_without_changing_defaults() -> Result<()> {
        let default = parse(&[]);
        let baseline = default.optimizer.settings(default.activation)?;
        assert!(!default.async_checkpoint);
        assert!(!baseline.execution.forward_only_validation);
        assert!(!baseline.execution.defer_loss_readback);
        assert_eq!(baseline.buckets(1024)?.lengths(), &[1024]);

        let args = parse(&[
            "--sequence-buckets",
            "256,512,1024",
            "--microbatch-rows",
            "2",
            "--async-checkpoint",
            "--defer-loss-readback",
            "--forward-only-validation",
        ]);
        let settings = args.optimizer.settings(args.activation)?;
        assert!(args.async_checkpoint);
        assert!(settings.execution.forward_only_validation);
        assert!(settings.execution.defer_loss_readback);
        assert_eq!(settings.microbatch_rows.get(), 2);
        assert_eq!(settings.buckets(1024)?.lengths(), &[256, 512, 1024]);
        Ok(())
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
        let schedule = make_schedule(args.peak_lr, args.schedule_targets, 1000)?;
        assert_eq!(
            metadata(schedule),
            json!({
                "name":"cosine", "peak":3e-4_f32, "total":1000,
                "warmup":10, "floor_ratio":0.1,
            })
        );
        for (tokens, fraction) in [(5, 0.5), (10, 1.), (505, 0.55), (1000, 0.1)] {
            assert!((schedule.rate(tokens)? / DEFAULT_PEAK - fraction).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn prefix_follows_full_schedule_and_binds_resume_options() -> Result<()> {
        let args = parse(&["--peak-lr", "1e-4", "--schedule-targets", "10001"]);
        let prefix = make_schedule(args.peak_lr, args.schedule_targets, 1000)?;
        let full = make_schedule(1e-4, None, 10001)?;
        assert_eq!(metadata(prefix), metadata(full));
        assert_eq!(metadata(prefix)["warmup"], 101);
        for tokens in [1, 101, 500, 1000] {
            assert_eq!(prefix.rate(tokens)?.to_bits(), full.rate(tokens)?.to_bits());
        }
        for i in 1..=300 {
            let peak = i as f32 / 1_000_000.;
            let schedule = make_schedule(peak, Some(10001), 1000)?;
            let mut saved: serde_json::Value =
                serde_json::from_slice(&serde_json::to_vec_pretty(&metadata(schedule))?)?;
            normalize_saved_peak(&mut saved);
            assert_eq!(saved, metadata(schedule));
            assert_ne!(
                saved,
                metadata(make_schedule(peak.next_up(), Some(10001), 1000)?)
            );
            assert_ne!(saved, metadata(make_schedule(peak, None, 1000)?));
        }
        Ok(())
    }

    #[test]
    fn invalid_schedule_parameters_are_rejected() {
        for peak in [0., -1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(make_schedule(peak, None, 10).is_err());
        }
        for targets in [0, 9] {
            assert!(make_schedule(DEFAULT_PEAK, Some(targets), 10).is_err());
        }
        assert!(make_schedule(DEFAULT_PEAK, Some(10), 10).is_ok());
    }
}
