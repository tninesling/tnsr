use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::{path::PathBuf, time::Instant};
use tnsr_hf::SessionArgs;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}
#[derive(Subcommand)]
enum Action {
    /// Inspect the container, decoder roles and KV size without preparing a decoder.
    Inspect { model: PathBuf },
    /// Validate packed weights and report CUDA allocation bytes without a GPU.
    #[cfg(feature = "cuda")]
    CudaPlan {
        model: PathBuf,
        #[arg(long, default_value_t = 8192)]
        context: usize,
    },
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
        #[command(flatten)]
        session: SessionArgs,
    },
    /// Export a native Rust LM checkpoint as a standalone CPU inference GGUF.
    Quantize(tnsr_hf::Quantize),
    /// Fine-tune a native Rust LM with simulated weight quantization on CPU.
    Qat(tnsr_hf::qat::Args),
    /// Evaluate native GGUF perplexity and check fake-quantized training logits.
    Score(tnsr_hf::Score),
    ExportHf {
        source: PathBuf,
        tokenizer: PathBuf,
        to: PathBuf,
    },
    ExportGguf {
        /// Use Q8_0 for aligned weight matrices.
        #[arg(long)]
        q8: bool,
        /// Use Q4_0 for aligned weight matrices.
        #[arg(long, conflicts_with = "q8")]
        q4: bool,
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
        #[cfg(feature = "cuda")]
        Action::CudaPlan { model, context } => {
            let model = tnsr_hf::Model::load(&model)?;
            let plan = model.cuda_plan(context)?.memory()?;
            println!(
                "{}",
                serde_json::json!({
                    "context":context, "weights_bytes":plan.weights, "kv_bytes":plan.kv,
                    "workspace_bytes":plan.workspace, "total_bytes":plan.required(0)?,
                })
            );
            Ok(())
        }
        Action::Score(args) => {
            println!("{}", serde_json::to_string_pretty(&tnsr_hf::score(&args)?)?);
            Ok(())
        }
        Action::Qat(args) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&tnsr_hf::qat::run(&args)?)?
            );
            Ok(())
        }
        Action::Quantize(args) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&tnsr_hf::quantize(&args)?)?
            );
            Ok(())
        }
        Action::ExportHf {
            source,
            tokenizer,
            to,
        } => tnsr_hf::export_hf(&source, &tokenizer, &to),
        Action::ExportGguf { source, to, q8, q4 } => {
            if q4 {
                tnsr_hf::export_gguf_with_format(&source, &to, tnsr_hf::Quantization::Q4_0)
            } else {
                tnsr_hf::export_gguf(&source, &to, q8)
            }
        }
        Action::Generate {
            model,
            prompt,
            raw,
            tokens,
            logits,
            session,
        } => {
            let start = Instant::now();
            let (model, mut decoder) = session.load(&model)?;
            let prompt = if raw {
                prompt
            } else {
                model.render(&[("user".into(), prompt)])?
            };
            let ids = model.encode(&prompt)?;
            anyhow::ensure!(
                tokens > 0
                    && ids
                        .len()
                        .checked_add(tokens)
                        .is_some_and(|n| n <= decoder.capacity()),
                "invalid context budget"
            );
            let load = start.elapsed();
            let mut scores = decoder.prefill(&ids)?;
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
                serde_json::json!({"revision":model.revision(),"backend":session.backend(),"context":decoder.capacity(),"prompt":prompt,"ids":ids,"generated":generated,"response":model.decode(&generated)?,"load_ms":load.as_millis(),"prefill_ms":prefill.as_millis(),"decode_ms":decoding.elapsed().as_millis()})
            );
            Ok(())
        }
    }
}
