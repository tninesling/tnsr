//! Teacher-forced candidate probabilities under the full vocabulary softmax.
use super::{cached, dataset, load};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{
    io::{self, BufRead, Write},
    path::Path,
};

#[derive(Deserialize)]
struct Prompt {
    version: u32,
    id: String,
    prompt_ids: Vec<u32>,
    candidate_ids: Vec<u32>,
}

fn log_probs(logits: &[f32], choices: &[u32]) -> Result<Vec<f64>> {
    ensure!(
        !logits.is_empty() && logits.iter().all(|v| v.is_finite()),
        "invalid logits"
    );
    ensure!(
        !choices.is_empty() && choices.iter().all(|&i| (i as usize) < logits.len()),
        "invalid candidates"
    );
    let peak = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let log_sum = logits
        .iter()
        .map(|&x| (f64::from(x) - peak).exp())
        .sum::<f64>()
        .ln();
    Ok(choices
        .iter()
        .map(|&i| (f64::from(logits[i as usize]) - peak) - log_sum)
        .collect())
}

pub fn score_next(checkpoint: &Path, tokenizer: &Path) -> Result<()> {
    let (state, model) = load(checkpoint)?;
    let vocab = model.config().vocab;
    dataset::check_tokenizer(tokenizer, &state.tokenizer_sha256, vocab)?;
    let mut decoder = cached::Decoder::new(&model)?;
    drop(model);
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let req: Prompt = serde_json::from_str(&line?)?;
        ensure!(
            req.version == 1
                && !req.id.is_empty()
                && !req.prompt_ids.is_empty()
                && req.prompt_ids.len() <= state.sequence
                && req.prompt_ids.iter().all(|&i| (i as usize) < vocab),
            "invalid next-token request"
        );
        decoder.reset();
        let logits = decoder.append(&req.prompt_ids)?;
        let scores = log_probs(&logits, &req.candidate_ids)?;
        let reply = serde_json::json!({"version":1, "id":req.id, "log_probs":scores});
        writeln!(output, "{reply}")?;
        output.flush()?;
    }
    Ok(())
}

#[test]
fn full_vocab_normalizer_and_order() -> Result<()> {
    let scores = log_probs(&[1000., 1001., 1000.], &[1, 0])?;
    assert!((scores[0] - scores[1] - 1.).abs() < 1e-10);
    assert!((scores[0].exp() + 2. * scores[1].exp() - 1.).abs() < 1e-10);
    assert!(log_probs(&[1.], &[1]).is_err());
    Ok(())
}
