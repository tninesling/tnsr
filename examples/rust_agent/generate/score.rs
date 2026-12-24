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

pub(super) fn log_probs(logits: &[f32], choices: &[u32], temperature: f64) -> Result<Vec<f64>> {
    ensure!(
        temperature.is_finite() && temperature > 0. && temperature.recip().is_finite(),
        "invalid temperature"
    );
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
        .map(|&x| ((f64::from(x) - peak) / temperature).exp())
        .sum::<f64>()
        .ln();
    let scores: Vec<_> = choices
        .iter()
        .map(|&i| (f64::from(logits[i as usize]) - peak) / temperature - log_sum)
        .collect();
    ensure!(
        scores.iter().all(|x| x.is_finite()),
        "nonfinite log probability"
    );
    Ok(scores)
}

pub fn score_next(checkpoint: &Path, tokenizer: &Path) -> Result<()> {
    let (state, model) = load(checkpoint)?;
    let vocab = model.config().vocab;
    dataset::check_tokenizer(tokenizer, &state.tokenizer_sha256, vocab)?;
    let mut decoder = super::cache(&model)?;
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
        let scores = log_probs(&logits, &req.candidate_ids, 1.)?;
        let reply = serde_json::json!({"version":1, "id":req.id, "log_probs":scores});
        writeln!(output, "{reply}")?;
        output.flush()?;
    }
    Ok(())
}

#[test]
fn full_vocab_normalizer_and_order() -> Result<()> {
    let scores = log_probs(&[1000., 1001., 1000.], &[1, 0], 1.)?;
    assert!((scores[0] - scores[1] - 1.).abs() < 1e-10);
    assert!((scores[0].exp() + 2. * scores[1].exp() - 1.).abs() < 1e-10);
    assert!(log_probs(&[1.], &[1], 1.).is_err());
    Ok(())
}

#[derive(Deserialize)]
pub(super) struct Actions {
    version: u32,
    pub(super) id: String,
    pub(super) prompt_ids: Vec<u32>,
    pub(super) response_ids: Vec<u32>,
    pub(super) temperature: f64,
}

impl Actions {
    pub(super) fn validate(&self, vocab: usize, sequence: usize) -> Result<()> {
        ensure!(
            self.version == 1
                && !self.id.is_empty()
                && !self.prompt_ids.is_empty()
                && !self.response_ids.is_empty()
                && self
                    .prompt_ids
                    .len()
                    .checked_add(self.response_ids.len())
                    .is_some_and(|n| n <= sequence)
                && self
                    .prompt_ids
                    .iter()
                    .chain(&self.response_ids)
                    .all(|&t| (t as usize) < vocab)
                && self.temperature > 0.
                && self.temperature.is_finite()
                && self.temperature.recip().is_finite(),
            "invalid scoring request or context overflow"
        );
        Ok(())
    }
}

/// Score every action, including a sampled stop token. The public Apollo
/// command retains its original tuple format and negative log probability sign.
pub fn score_actions(checkpoint: &Path, tokenizer: &Path) -> Result<()> {
    serve_scores(checkpoint, tokenizer, true)
}

pub fn score_targets(checkpoint: &Path, tokenizer: &Path) -> Result<()> {
    serve_scores(checkpoint, tokenizer, false)
}

fn serve_scores(checkpoint: &Path, tokenizer: &Path, actions: bool) -> Result<()> {
    let (state, model) = load(checkpoint)?;
    let vocab = model.config().vocab;
    dataset::check_tokenizer(tokenizer, &state.tokenizer_sha256, vocab)?;
    let mut decoder = super::cache(&model)?;
    drop(model);
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let req: Actions = if actions {
            serde_json::from_str(&line)?
        } else {
            let (id, prompt_ids, response_ids) = serde_json::from_str(&line)?;
            Actions {
                version: 1,
                id,
                prompt_ids,
                response_ids,
                temperature: 1.,
            }
        };
        req.validate(vocab, state.sequence)?;
        let mut scores = action_scores(
            &mut decoder,
            &req.prompt_ids,
            &req.response_ids,
            req.temperature,
        )?;
        if actions {
            let reply = serde_json::json!({"version":1, "id":req.id, "response_ids":req.response_ids,
                                         "ref_logprobs":scores});
            serde_json::to_writer(&mut output, &reply)?;
        } else {
            for v in &mut scores {
                *v = -*v;
            }
            serde_json::to_writer(&mut output, &(req.id, scores))?;
        }
        writeln!(output)?;
        output.flush()?;
    }
    Ok(())
}

fn action_scores(
    decoder: &mut cached::Decoder,
    prompt: &[u32],
    targets: &[u32],
    temperature: f64,
) -> Result<Vec<f64>> {
    let mut scores = Vec::with_capacity(targets.len());
    for (i, target) in targets.iter().enumerate() {
        let logits = if i == 0 {
            decoder.prefill(prompt)?
        } else {
            decoder.append(&targets[i - 1..i])?
        };
        scores.push(log_probs(&logits, std::slice::from_ref(target), temperature)?[0]);
    }
    Ok(scores)
}

#[test]
fn looped_teacher_forcing_matches_independent_prefixes() -> Result<()> {
    use tnsr::nn::{LayerLoop, RotaryDecoderConfig};
    use tnsr_lm::Decoder as RotaryDecoder;
    let config = RotaryDecoderConfig {
        vocab: 11,
        width: 8,
        hidden: 16,
        heads: 2,
        layers: 3,
        max_sequence: 8,
        layer_loop: Some(LayerLoop {
            start: 1,
            end: 2,
            repeats: 3,
        }),
        ..RotaryDecoderConfig::RUST_126M
    };
    let model = RotaryDecoder::new(config, 42)?;
    let mut decoder = super::cache(&model)?;
    let prompt = [5, 3, 7];
    let targets = [9, 2, 10];
    let scores = action_scores(&mut decoder, &prompt, &targets, 1.)?;
    let mut prefix = prompt.to_vec();
    for (value, token) in scores.iter().zip(targets) {
        let logits = super::reference(&model, &prefix)?;
        assert!((value - log_probs(&logits, &[token], 1.)?[0]).abs() < 1e-5);
        prefix.push(token);
    }
    assert_eq!(action_scores(&mut decoder, &prompt, &targets, 1.)?, scores);
    assert!(action_scores(&mut decoder, &prompt, &[11], 1.).is_err());
    Ok(())
}

#[test]
fn action_alignment_eos_and_prefix_reuse() -> Result<()> {
    use super::{Backend, Request, Sampling, generate};
    use tnsr::nn::RotaryDecoderConfig;
    use tnsr_lm::Decoder as RotaryDecoder;
    let model = RotaryDecoder::new(
        RotaryDecoderConfig {
            vocab: 269,
            width: 8,
            hidden: 16,
            heads: 2,
            layers: 2,
            max_sequence: 10,
            ..RotaryDecoderConfig::RUST_126M
        },
        42,
    )?;
    let mut sampler = Backend::Cached(Box::new(super::cache(&model)?));
    let mut frozen = super::cache(&model)?;
    let a = [257, 261, 268];
    let b = [257, 260, 268];
    for (seed, prompt, temperature) in [(42, a, 0.8), (4, a, 0.4), (77, b, 1.2), (42, a, 0.8)] {
        let request = Request {
            id: "sample".into(),
            version: 1,
            prompt_ids: prompt.to_vec(),
            max_new_tokens: 7,
            stop_ids: Vec::new(),
            return_logprobs: true,
            sampling: Some(Sampling { seed, temperature }),
        };
        let result = generate(&mut sampler, 269, 10, request)?;
        let mut actions: Vec<u32> = serde_json::from_value(result["response_ids"].clone())?;
        let behavior: Vec<f64> = serde_json::from_value(result["old_logprobs"].clone())?;
        assert_eq!(
            action_scores(&mut frozen, &prompt, &actions, temperature)?,
            behavior
        );
        actions[6] = 258; // Rescore a trajectory ending in EOS under the same prefix.
        let scores = action_scores(&mut frozen, &prompt, &actions, temperature)?;
        assert_eq!(scores.len(), 7);
        let mut prefix = prompt.to_vec();
        for (score, action) in scores.iter().zip(actions) {
            let logits = super::reference(&model, &prefix)?;
            let p = |v: f32| (f64::from(v) / temperature).exp();
            let expected = p(logits[action as usize]) / logits.iter().copied().map(p).sum::<f64>();
            assert!((score - expected.ln()).abs() < 1e-5);
            prefix.push(action);
        }
    }
    for temp in [0., -0.5, f64::NAN, f64::INFINITY] {
        assert!(action_scores(&mut frozen, &a, &[258], temp).is_err());
    }
    Ok(())
}
