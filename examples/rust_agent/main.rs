//! Offline interchange check, bounded CUDA training and reference generation.
#[cfg(any(feature = "cuda", test))]
mod batch;
mod checkpoint;
pub use checkpoint::import_lm;
pub use grpo::import_grpo;
mod dataset;
mod generate;
mod grpo;
#[cfg(any(feature = "cuda", test))]
mod metrics;
#[cfg(any(feature = "cuda", test))]
mod optimizer;
use tnsr_lm::{Decoder as RotaryDecoder, Preset};
#[cfg(feature = "cuda")]
mod train;
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tnsr::parameters::NamedParameters;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print preset sizes and zero-based physical layer execution orders as JSON.
    Models,
    /// Score each target in order using cached FP32 decoding. JSONL [id, prompt_ids, target_ids].
    ScoreTargets {
        checkpoint: PathBuf,
        tokenizer: PathBuf,
    },
    /// Sampled-action log probabilities at the request temperature, including any stop action.
    ScoreActions {
        checkpoint: PathBuf,
        tokenizer: PathBuf,
        #[cfg(feature = "cuda")]
        #[command(flatten)]
        device: generate::Device,
        /// Keep a frozen CUDA decoder resident. Each line is a JSON array of 1..=batch-size requests.
        #[cfg(feature = "cuda")]
        #[arg(long, requires = "cuda")]
        worker: bool,
    },
    /// Verify every row and digest offline, without constructing a model.
    Inspect { dataset: PathBuf },
    /// Apply grouped, clipped policy gradients to a batch of scored rollouts.
    Grpo(grpo::Options),
    /// Score candidate next tokens for each JSONL prompt using the cached CPU decoder.
    ScoreNext {
        checkpoint: PathBuf,
        tokenizer: PathBuf,
    },
    /// Autoregressive generation, greedy unless the request specifies sampling. JSONL on stdin and stdout.
    Generate {
        checkpoint: PathBuf,
        tokenizer: PathBuf,
        /// Use the incremental FP32 CPU path with per-request KV caching.
        #[arg(long)]
        #[cfg_attr(feature = "cuda", arg(conflicts_with = "cuda"))]
        cached: bool,
        #[cfg(feature = "cuda")]
        #[command(flatten)]
        device: generate::Device,
    },
    #[cfg(feature = "cuda")]
    /// Run a specified number of updates and save a resumable checkpoint.
    Train(Box<train::Options>),
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    version: u32,
    tokenizer_sha256: String,
    dataset_sha256: String,
    split_sha256: String,
    sequence: usize,
    seed: u64,
    step: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    training_seconds: Option<f64>,
    valid_tokens: u64,
    padded_positions: u64,
    next_row: usize,
    rows_per_update: usize,
    schedule: serde_json::Value,
    optimizer: serde_json::Value,
}

// Reject execution by older readers that ignore attention metadata.
fn checkpoint_version(config: tnsr_lm::ModelConfig) -> u32 {
    config.checkpoint_version()
}

fn load(path: &Path) -> Result<(State, RotaryDecoder)> {
    if tnsr_io::is_bundle(path)? {
        return load_bundle(&tnsr_io::Bundle::open(path)?);
    }
    load_legacy(path)
}

fn load_legacy(path: &Path) -> Result<(State, RotaryDecoder)> {
    let state: State = serde_json::from_slice(&fs::read(path.join("state.json"))?)?;
    let (params, config) = NamedParameters::load(path.join("model"))?;
    bind(state, params, config)
}

fn load_bundle(bundle: &tnsr_io::Bundle) -> Result<(State, RotaryDecoder)> {
    let state: State = serde_json::from_value(
        bundle
            .state
            .clone()
            .context("missing Rust checkpoint state")?,
    )?;
    let grpo = state.schedule["name"] == "grpo";
    ensure!(
        bundle.application == if grpo { "rust-grpo" } else { "rust-lm" },
        "checkpoint application mismatch"
    );
    bind(state, bundle.model.load_weights()?, bundle.config.clone())
}

fn bind(
    state: State,
    params: NamedParameters,
    config: serde_json::Value,
) -> Result<(State, RotaryDecoder)> {
    ensure!(
        matches!(state.version, 1..=3)
            && state.step > 0
            && state.split_sha256 == dataset::split_hash(),
        "incompatible checkpoint"
    );
    ensure!(
        params.aliases().is_empty() && params.iter().all(|(_, p)| p.group == "train"),
        "invalid decoder parameter groups or aliases"
    );
    let model = RotaryDecoder::from_parameters(serde_json::from_value(config)?, params)?;
    ensure!(
        state.version == checkpoint_version(model.config()),
        "checkpoint version and model configuration disagree"
    );
    ensure!(
        (2..=model.config().max_sequence).contains(&state.sequence),
        "invalid context"
    );
    Ok((state, model))
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Models => {
            let mut models = Vec::new();
            for preset in Preset::value_variants() {
                let config = preset.config();
                if let Some(name) = preset.to_possible_value() {
                    models.push(serde_json::json!({
                        "name": name.get_name(),
                        "parameters": config.parameter_count()?,
                        "physical_layers": config.layers,
                        "effective_layers": config.effective_layers()?,
                        "layer_order": config.layer_order()?,
                    }));
                }
            }
            println!("{}", serde_json::to_string(&models)?);
            Ok(())
        }
        Command::ScoreTargets {
            checkpoint,
            tokenizer,
        } => generate::score_targets(&checkpoint, &tokenizer),
        Command::ScoreActions {
            checkpoint,
            tokenizer,
            #[cfg(feature = "cuda")]
            device,
            #[cfg(feature = "cuda")]
            worker,
        } => {
            #[cfg(feature = "cuda")]
            if device.cuda {
                let mode = if worker {
                    generate::BatchMode::ScoreWorker
                } else {
                    generate::BatchMode::Score
                };
                return generate::batched(&checkpoint, &tokenizer, device.batch_size, mode);
            }
            generate::score_actions(&checkpoint, &tokenizer)
        }
        Command::Grpo(opts) => grpo::run(opts),
        Command::Inspect { dataset } => {
            let data = dataset::Dataset::open(&dataset)?;
            println!(
                "sequence={} vocab={} train_rows={} validation_rows={} train_targets={}",
                data.sequence,
                data.vocab_size,
                data.rows("train"),
                data.rows("validation"),
                data.train_targets()
            );
            Ok(())
        }
        Command::ScoreNext {
            checkpoint,
            tokenizer,
        } => generate::score_next(&checkpoint, &tokenizer),
        Command::Generate {
            checkpoint,
            tokenizer,
            cached,
            #[cfg(feature = "cuda")]
            device,
        } => {
            #[cfg(feature = "cuda")]
            if device.cuda {
                return generate::batched(
                    &checkpoint,
                    &tokenizer,
                    device.batch_size,
                    generate::BatchMode::Generate,
                );
            }
            generate::serve(&checkpoint, &tokenizer, cached)
        }
        #[cfg(feature = "cuda")]
        Command::Train(options) => train::run(*options),
    }
}
