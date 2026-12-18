//! Offline interchange check, bounded CUDA training and reference generation.
#[cfg(feature = "cuda")]
mod checkpoint;
mod dataset;
mod generate;
#[cfg(feature = "cuda")]
mod metrics;
#[cfg(feature = "cuda")]
mod preset;
#[cfg(feature = "cuda")]
mod train;
use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tnsr::{nn::RotaryDecoder, parameters::NamedParameters};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Verify every row and digest offline, without constructing a model.
    Inspect { dataset: PathBuf },
    /// Score candidate next tokens for each JSONL prompt using the cached CPU decoder.
    ScoreNext {
        checkpoint: PathBuf,
        tokenizer: PathBuf,
    },
    /// CPU generation, greedy unless the request specifies sampling. JSONL on stdin and stdout.
    Generate {
        checkpoint: PathBuf,
        tokenizer: PathBuf,
        /// Use the incremental FP32 CPU path with per-request KV caching.
        #[arg(long)]
        cached: bool,
    },
    #[cfg(feature = "cuda")]
    /// Run a specified number of updates and save a resumable checkpoint.
    Train(Box<train::Options>),
}

#[derive(Serialize, Deserialize)]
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

fn load(path: &Path) -> Result<(State, RotaryDecoder)> {
    let state: State = serde_json::from_slice(&fs::read(path.join("state.json"))?)?;
    ensure!(
        state.version == 1 && state.step > 0 && state.split_sha256 == dataset::split_hash(),
        "incompatible checkpoint"
    );
    let (params, config) = NamedParameters::load(path.join("model"))?;
    let model = RotaryDecoder::from_parameters(serde_json::from_value(config)?, params)?;
    ensure!(
        (2..=model.config().max_sequence).contains(&state.sequence),
        "invalid context"
    );
    Ok((state, model))
}

fn main() -> Result<()> {
    match Cli::parse().command {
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
        } => generate::serve(&checkpoint, &tokenizer, cached),
        #[cfg(feature = "cuda")]
        Command::Train(options) => train::run(*options),
    }
}
