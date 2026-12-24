//! Replay raw token IDs against one resident, empty-cache CUDA session per trial.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use ring::digest::{SHA256, digest};
use serde_json::json;
use std::{fs, path::PathBuf, time::Instant};
use tnsr_hf::Model;
use tnsr_inference::TokenSession;

#[derive(Parser)]
struct Args {
    model: PathBuf,
    trace: PathBuf,
    #[arg(long, default_value_t = 8256)]
    context: usize,
    #[arg(long, default_value_t = 16)]
    tokens: usize,
    #[arg(long, default_value_t = 3)]
    trials: usize,
}

fn greedy(scores: &[f32], vocab: usize, eos: usize) -> Result<u32> {
    let id = scores
        .get(..vocab)
        .context("short vocabulary")?
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != eos)
        .max_by(|a, b| a.1.total_cmp(b.1))
        .context("empty vocabulary")?
        .0;
    Ok(u32::try_from(id)?)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let trace = fs::read(&args.trace)?;
    let ids: Vec<u32> = serde_json::from_slice(&trace)?;
    ensure!(
        args.trials > 0
            && args.tokens >= 2
            && !ids.is_empty()
            && ids
                .len()
                .checked_add(args.tokens)
                .is_some_and(|n| n <= args.context),
        "invalid trial count or context budget"
    );
    let start = Instant::now();
    let model = Model::load(&args.model)?;
    let mut session = model.cuda_session(args.context, 1 << 30)?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let vocab = model.vocabulary();
    let eos = usize::try_from(model.eos())?;
    ensure!(
        ids.iter().all(|&id| (id as usize) < vocab),
        "invalid token ID"
    );
    println!(
        "{}",
        json!({"engine":"tnsr","device":"cuda","model_sha256":model.revision(),
        "trace_sha256":hex(digest(&SHA256,&trace).as_ref()),"context":args.context,"tokens":args.tokens,
        "trials":args.trials,"load_ms":load_ms,"warmup_tokens":ids.len().min(512)})
    );
    for trial in 0..=args.trials {
        session.reset();
        let prompt = if trial == 0 {
            &ids[..ids.len().min(512)]
        } else {
            &ids
        };
        let mut generated = Vec::with_capacity(args.tokens);
        let start = Instant::now();
        let scores = session.prefill(prompt)?;
        let prefill = start.elapsed();
        let mut next = greedy(&scores, vocab, eos)?;
        generated.push(next);
        let ttft = start.elapsed();
        for _ in 1..args.tokens {
            next = greedy(&session.append(&[next])?, vocab, eos)?;
            generated.push(next);
        }
        let total = start.elapsed();
        ensure!(
            session.position() == prompt.len() + args.tokens - 1,
            "wrong decoder position"
        );
        if trial != 0 {
            let bytes: Vec<_> = scores.into_iter().flat_map(f32::to_le_bytes).collect();
            println!(
                "{}",
                json!({"trial":trial,"prompt_tokens":ids.len(),"generated":generated,
                "prefill_ms":prefill.as_secs_f64()*1000.,"ttft_ms":ttft.as_secs_f64()*1000.,
                "decode_ms":(total-ttft).as_secs_f64()*1000.,"total_ms":total.as_secs_f64()*1000.,
                "logits_sha256":hex(digest(&SHA256,&bytes).as_ref())})
            );
        }
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
