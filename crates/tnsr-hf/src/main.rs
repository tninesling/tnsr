use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::{path::PathBuf, time::Instant};
use tnsr_hf::Model;
use tnsr_inference::TokenSession;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}
#[derive(Subcommand)]
enum Action {
    /// Inspect the container, decoder roles and KV size without preparing a decoder.
    Inspect { model: PathBuf },
    Generate {
        model: PathBuf,
        prompt: String,
        /// Send plain text without a chat template.
        #[arg(long)]
        raw: bool,
        #[arg(long, default_value_t = 8)]
        tokens: usize,
        #[arg(long)]
        logits: Option<PathBuf>,
    },
    ExportHf {
        source: PathBuf,
        tokenizer: PathBuf,
        to: PathBuf,
    },
    ExportGguf {
        #[arg(long)]
        q8: bool,
        source: PathBuf,
        to: PathBuf,
    },
}
fn main() -> Result<()> {
    match Cli::parse().command {
        Action::Inspect { model } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&tnsr_hf::inspect(&model)?)?
            );
            Ok(())
        }
        Action::ExportHf {
            source,
            tokenizer,
            to,
        } => tnsr_hf::export_hf(&source, &tokenizer, &to),
        Action::ExportGguf { source, to, q8 } => tnsr_hf::export_gguf(&source, &to, q8),
        Action::Generate {
            model,
            prompt,
            raw,
            tokens,
            logits,
        } => {
            let start = Instant::now();
            let model = Model::load(&model)?;
            let prompt = if raw {
                prompt
            } else {
                model.render(&[("user".into(), prompt)])?
            };
            let ids = model.encode(&prompt)?;
            let mut decoder = model.session();
            anyhow::ensure!(
                tokens > 0
                    && ids
                        .len()
                        .checked_add(tokens)
                        .is_some_and(|n| n <= decoder.capacity()),
                "invalid context budget"
            );
            let load = start.elapsed();
            let mut scores = decoder.prefill_chunked(&ids, 128)?;
            let prefill = start.elapsed() - load;
            if let Some(path) = logits {
                std::fs::write(path, serde_json::to_vec(&scores)?)?;
            }
            let decoding = Instant::now();
            let mut generated = Vec::new();
            for n in 0..tokens {
                let next = u32::try_from(
                    scores[..model.vocabulary()]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .context("empty logits")?
                        .0,
                )?;
                if next == model.eos() {
                    break;
                }
                generated.push(next);
                if n + 1 < tokens {
                    scores = decoder.append(&[next])?;
                }
            }
            println!(
                "{}",
                serde_json::json!({"revision":model.revision(),"prompt":prompt,"ids":ids,"generated":generated,"response":model.decode(&generated)?,"load_ms":load.as_millis(),"prefill_ms":prefill.as_millis(),"decode_ms":decoding.elapsed().as_millis()})
            );
            Ok(())
        }
    }
}
