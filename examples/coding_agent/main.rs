#[cfg(all(test, not(feature = "cuda")))]
#[path = "infill/checkpoint.rs"]
#[allow(dead_code)]
mod checkpoint;
#[cfg(feature = "cuda")]
mod infill;
#[cfg(feature = "cuda")]
pub use infill::checkpoint::import_infill;
mod policy;
mod train;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use policy::Problem;
use std::path::{Path, PathBuf};
use tnsr::Runtime;
use tnsr::nn::{Gpt, GptConfig};
use tnsr::parameters::NamedParameters;
use tnsr_io::{Bundle, Snapshot};

#[derive(Parser)]
enum Command {
    /// Learn Rust span completion with GPU-resident Adam.
    #[cfg(feature = "cuda")]
    Pretrain(infill::Options),
    /// Score next-token and whole-span accuracy on fixed Rust windows.
    #[cfg(feature = "cuda")]
    Score {
        checkpoint: PathBuf,
        #[arg(long, default_value = "data/rust-source-v1/test.bin")]
        data: PathBuf,
    },
    /// Complete a missing span using a Rust pretraining checkpoint.
    #[cfg(feature = "cuda")]
    Fill {
        checkpoint: PathBuf,
        #[arg(long)]
        prefix: String,
        #[arg(long)]
        suffix: String,
    },
    /// Train from scratch on JSONL edits and save a fresh checkpoint.
    Train {
        #[arg(long, default_value = "examples/coding_agent/train.jsonl")]
        data: PathBuf,
        #[arg(long, default_value_t = 40)]
        epochs: usize,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.004)]
        learning_rate: f32,
        /// Also project the prompt for a performance comparison.
        #[arg(long)]
        full_logits: bool,
        #[arg(long)]
        output: PathBuf,
    },
    /// Score closed-loop edits on held-out problems.
    Eval {
        checkpoint: PathBuf,
        #[arg(long, default_value = "examples/coding_agent/eval.jsonl")]
        data: PathBuf,
    },
    /// Edit one marked span in memory. No file access or code execution.
    Edit {
        checkpoint: PathBuf,
        #[arg(long)]
        task: String,
        #[arg(long)]
        prefix: String,
        #[arg(long)]
        before: String,
        #[arg(long)]
        suffix: String,
    },
}

fn model() -> Gpt {
    Gpt::new(GptConfig {
        vocab_size: policy::VOCAB,
        max_sequence_length: policy::CONTEXT,
        embed_dim: 32,
        num_heads: 2,
        feed_forward_dim: 64,
        num_layers: 1,
        layer_norm_epsilon: 1e-5,
    })
}

fn config(gpt: &Gpt) -> serde_json::Value {
    let c = gpt.config();
    serde_json::json!({
        "format": "coding-agent-v1", "vocab": c.vocab_size, "context": c.max_sequence_length,
        "width": c.embed_dim, "heads": c.num_heads, "hidden": c.feed_forward_dim,
        "layers": c.num_layers, "epsilon": c.layer_norm_epsilon
    })
}

fn save(gpt: &Gpt, path: &Path) -> Result<()> {
    let mut archive = NamedParameters::default();
    for (name, p) in gpt.named_parameters() {
        archive.insert(name, p.values()?, p.shape().clone(), "gpt".into())?;
    }
    Bundle {
        application: "coding-agent".into(),
        model: Snapshot::capture(&archive)?,
        config: config(gpt),
        optimizer: None,
        state: None,
    }
    .publish(path)
}

pub fn import_gpt(path: &Path) -> Result<Bundle> {
    let (archive, metadata) = NamedParameters::load(path)?;
    let bundle = Bundle {
        application: "coding-agent".into(),
        model: Snapshot::capture(&archive)?,
        config: metadata,
        optimizer: None,
        state: None,
    };
    restore(&bundle)?;
    Ok(bundle)
}

fn load(path: &Path) -> Result<Gpt> {
    let bundle = if tnsr_io::is_bundle(path)? {
        Bundle::open(path)?
    } else {
        import_gpt(path)?
    };
    restore(&bundle)
}

fn restore(bundle: &Bundle) -> Result<Gpt> {
    ensure!(
        bundle.application == "coding-agent"
            && bundle.optimizer.is_none()
            && bundle.model.layout.aliases.is_empty()
            && bundle.model.layout.groups.values().all(|g| g == "gpt"),
        "incompatible GPT archive"
    );
    let archive = bundle.model.load_weights()?;
    let gpt = model();
    ensure!(
        bundle.config == config(&gpt),
        "incompatible model or tokenizer"
    );
    let parameters = gpt.named_parameters();
    archive.validate_names(&parameters.iter().map(|(name, _)| name.clone()).collect())?;
    for (name, p) in parameters {
        p.set_values(archive.get(&name, p.shape())?.values()?)?;
    }
    Ok(gpt)
}

fn main() -> Result<()> {
    let command = Command::parse();
    #[cfg(feature = "cuda")]
    let backend = tnsr::Backend::Ptx;
    #[cfg(not(feature = "cuda"))]
    let backend = tnsr::Backend::Cpu;
    eprintln!("backend={backend:?}");
    match command {
        #[cfg(feature = "cuda")]
        Command::Pretrain(args) => infill::run(args),
        #[cfg(feature = "cuda")]
        Command::Score { checkpoint, data } => infill::score(&checkpoint, &data),
        #[cfg(feature = "cuda")]
        Command::Fill {
            checkpoint,
            prefix,
            suffix,
        } => infill::fill(&checkpoint, &prefix, &suffix),
        Command::Train {
            data,
            epochs,
            batch_size,
            learning_rate,
            full_logits,
            output,
        } => {
            ensure!(
                !output.try_exists()?,
                "checkpoint already exists: {}",
                output.display()
            );
            let gpt = model();
            let mut runtime = Runtime::<f32>::with_backend(backend)?;
            train::run(
                &gpt,
                &mut runtime,
                &policy::read(&data)?,
                epochs,
                batch_size,
                learning_rate,
                full_logits,
            )?;
            save(&gpt, &output)
        }
        Command::Eval { checkpoint, data } => {
            let mut decoder = load(&checkpoint)?.decoder(backend, 1)?;
            policy::evaluate(&mut decoder, &policy::read(&data)?)
        }
        Command::Edit {
            checkpoint,
            task,
            prefix,
            before,
            suffix,
        } => {
            let mut decoder = load(&checkpoint)?.decoder(backend, 1)?;
            let problem = Problem {
                task,
                prefix,
                before,
                suffix,
            };
            let span = policy::edit(&mut decoder, &problem)?
                .context("invalid edit or no finish within three turns")?;
            println!("{}{}{}", problem.prefix, span, problem.suffix);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tnsr::Backend;

    #[test]
    fn trained_checkpoint_reloads_and_refuses_overwrite() -> Result<()> {
        let path = std::env::temp_dir().join(format!("tnsr-edit-{}", rand::random::<u64>()));
        let gpt = model();
        let examples = policy::read(Path::new("examples/coding_agent/train.jsonl"))?;
        let mut cpu = Runtime::<f32>::with_backend(Backend::Cpu)?;
        train::run(&gpt, &mut cpu, &examples[..2], 1, 3, 0.004, false)?;
        save(&gpt, &path)?;
        assert!(save(&gpt, &path).is_err());
        let restored = load(&path)?;
        std::fs::remove_dir_all(&path)?;
        let logits = |model: &Gpt| model.decoder(Backend::Cpu, 1)?.decode(&[10, 20, 30]);
        let before = logits(&gpt)?;
        let after = logits(&restored)?;
        assert!(before.iter().zip(after).all(|(x, y)| (x - y).abs() < 1e-6));
        assert!(
            before
                .iter()
                .zip(logits(&model())?)
                .any(|(x, y)| (x - y).abs() > 1e-4)
        );
        Ok(())
    }
}
