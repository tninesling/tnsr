use super::{
    checkpoint,
    corpus::{self, Corpus, LEN, VOCAB},
};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, path::Path};
use tnsr::{Backend, Executor, Runtime, graph::TensorGraph, tensor::Input};

fn greedy(scores: &[f32]) -> Result<usize> {
    ensure!(scores.iter().all(|x| x.is_finite()), "nonfinite logits");
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(id, _)| id)
        .context("empty vocabulary")
}

// The causal graph sees only the true prefix at each position. A whole span
// matches iff every greedy decision, including END, matches along that path.
pub fn score(checkpoint: &Path, path: &Path) -> Result<()> {
    let (gpt, state, _) = checkpoint::load(checkpoint)?;
    let corpus = Corpus::read(path)?;
    ensure!(
        corpus.fingerprint() != state.corpus[0],
        "refusing to score on training source"
    );
    let mut runtime = Runtime::<f32>::with_backend(Backend::Ptx)?;
    let batch = state.batch;
    ensure!((1..=32).contains(&batch), "invalid checkpoint batch size");
    let graph: TensorGraph<f32> = gpt.forward(Input::new("tokens", vec![batch, LEN])).into();
    let mut correct = 0;
    let mut tokens = 0;
    let mut exact = 0;
    for seed in 0..32 {
        let mut feeds = corpus.batch(batch, seed, true)?;
        let input = feeds.remove("tokens").context("missing tokens")?;
        let logits = runtime.execute(&graph, HashMap::from([("tokens".into(), input)]))?;
        ensure!(logits.len() == batch * LEN * VOCAB, "wrong logit count");
        for row in 0..batch {
            let mut matched = true;
            for i in row * LEN..(row + 1) * LEN {
                if feeds["weights"][i] == 0.0 {
                    continue;
                }
                tokens += 1;
                let id = greedy(&logits[i * VOCAB..(i + 1) * VOCAB])?;
                if f32::from(u16::try_from(id)?) == feeds["targets"][i] {
                    correct += 1;
                } else {
                    matched = false;
                }
            }
            exact += usize::from(matched);
        }
    }
    println!(
        "step={} exact_spans={exact}/{} correct_tokens={correct}/{tokens}",
        state.step,
        32 * batch
    );
    Ok(())
}

pub fn fill(checkpoint: &Path, prefix: &str, suffix: &str) -> Result<()> {
    let ids = corpus::prompt(prefix.as_bytes(), suffix.as_bytes());
    ensure!(ids.len() < LEN, "prefix and suffix exceed context");
    let (model, _, _) = checkpoint::load(checkpoint)?;
    let mut decoder = model.decoder(Backend::Ptx, 1)?;
    let mut logits = decoder.decode(&ids.into_iter().map(usize::from).collect::<Vec<_>>())?;
    let mut output = Vec::new();
    loop {
        let scores = &logits[logits.len() - VOCAB..];
        let id = greedy(scores)?;
        if id == usize::from(corpus::END) {
            break;
        }
        ensure!(decoder.len() < LEN, "unterminated completion");
        output.push(u8::try_from(id).context("unexpected control token")?);
        logits = decoder.decode(&[id])?;
    }
    println!("{prefix}{}{suffix}", String::from_utf8(output)?);
    Ok(())
}
