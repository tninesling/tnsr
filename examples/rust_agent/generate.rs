mod cached;
mod linear;
mod score;
use super::{dataset, load};
use anyhow::{Context, Result, ensure};
use rand::{
    SeedableRng,
    distr::{Distribution, weighted::WeightedIndex},
    rngs::StdRng,
};
pub use score::score_next;
use serde::Deserialize;
use std::{
    collections::HashMap,
    io::{self, BufRead, Write},
    path::Path,
};
use tnsr::{
    Executor, SimpleExecutor,
    nn::RotaryDecoder,
    tensor::{IndexTensor, ValueDType},
};

#[derive(Deserialize)]
struct Request {
    version: u32,
    id: String,
    prompt_ids: Vec<u32>,
    max_new_tokens: usize,
    stop_ids: Vec<u32>,
    sampling: Option<Sampling>,
}

#[derive(Deserialize)]
struct Sampling {
    temperature: f64,
    seed: u64,
}

fn choose(values: &[f32], sampler: Option<&mut (f64, StdRng)>) -> Result<usize> {
    let (greedy, &peak) = values
        .iter()
        .enumerate()
        .rev()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .context("empty logits")?;
    let Some((temperature, rng)) = sampler else {
        return Ok(greedy);
    };
    ensure!(
        temperature.is_finite() && *temperature > 0.,
        "invalid temperature"
    );
    let weights = values
        .iter()
        .map(|&logit| ((f64::from(logit) - f64::from(peak)) / *temperature).exp());
    Ok(WeightedIndex::new(weights)?.sample(rng))
}

enum Backend {
    Reference(RotaryDecoder),
    Cached(Box<cached::Decoder>),
}

fn reference(model: &RotaryDecoder, ids: &[u32]) -> Result<Vec<f32>> {
    let input = IndexTensor::constant(ids.to_owned(), vec![1, ids.len()])?;
    let logits = model
        .forward(input, ValueDType::F32)?
        .narrow(1, ids.len() - 1, 1);
    SimpleExecutor::new().execute(&logits.into(), HashMap::new())
}

fn generate(
    backend: &mut Backend,
    vocab: usize,
    sequence: usize,
    request: Request,
) -> Result<serde_json::Value> {
    let mut ids = request.prompt_ids;
    let n = ids.len();
    ensure!(
        request.version == 1
            && !request.id.is_empty()
            && n > 0
            && request.max_new_tokens > 0
            && n.checked_add(request.max_new_tokens)
                .is_some_and(|x| x <= sequence),
        "invalid request or context overflow"
    );
    ensure!(
        ids.iter()
            .chain(&request.stop_ids)
            .all(|&i| (i as usize) < vocab),
        "out of range ID"
    );
    if let Backend::Cached(decoder) = backend {
        decoder.reset();
    }
    let mut sampler = request
        .sampling
        .map(|options| (options.temperature, StdRng::seed_from_u64(options.seed)));
    for i in 0..request.max_new_tokens {
        let values = match backend {
            Backend::Reference(model) => reference(model, &ids)?,
            Backend::Cached(decoder) => {
                decoder.append(if i == 0 { &ids } else { &ids[ids.len() - 1..] })?
            }
        };
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite logits");
        let token = u32::try_from(choose(&values, sampler.as_mut())?)?;
        if request.stop_ids.contains(&token) {
            break;
        }
        ids.push(token);
    }
    Ok(serde_json::json!({"version":1,"id":request.id,"generated_ids":&ids[n..]}))
}

pub fn serve(checkpoint: &Path, tokenizer: &Path, cached: bool) -> Result<()> {
    let (state, model) = load(checkpoint)?;
    dataset::check_tokenizer(tokenizer, &state.tokenizer_sha256, model.config().vocab)?;
    let vocab = model.config().vocab;
    let mut backend = if cached {
        let packed = cached::Decoder::new(&model)?;
        drop(model);
        Backend::Cached(Box::new(packed))
    } else {
        Backend::Reference(model)
    };
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let reply = generate(
            &mut backend,
            vocab,
            state.sequence,
            serde_json::from_str(&line?)?,
        )?;
        writeln!(output, "{reply}")?;
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn greedy_stop_and_budget() -> Result<()> {
    use tnsr::nn::RotaryDecoderConfig;
    let model = RotaryDecoder::new(
        RotaryDecoderConfig {
            vocab: 269,
            width: 8,
            heads: 1,
            layers: 1,
            hidden: 16,
            ..RotaryDecoderConfig::RUST_126M
        },
        42,
    )?;
    let req = |stop_ids| Request {
        version: 1,
        id: "test".into(),
        prompt_ids: vec![257, 268],
        max_new_tokens: 1,
        stop_ids,
        sampling: None,
    };
    let mut backend = Backend::Reference(model);
    let reply = generate(&mut backend, 269, 3, req(vec![]))?;
    let ids: Vec<u32> = serde_json::from_value(reply["generated_ids"].clone())?;
    assert_eq!(ids.len(), 1);
    assert_eq!(
        generate(&mut backend, 269, 3, req(ids))?["generated_ids"],
        serde_json::json!([])
    );
    assert!(generate(&mut backend, 269, 2, req(vec![])).is_err());
    Ok(())
}

#[test]
fn cached_prefill_and_decode_match_graph_after_reset() -> Result<()> {
    use tnsr::nn::RotaryDecoderConfig;
    for (width, heads) in [(12, 3), (64, 1), (128, 2)] {
        let model = RotaryDecoder::new(
            RotaryDecoderConfig {
                vocab: 269,
                width,
                heads,
                layers: 2,
                hidden: 2 * width + 3,
                max_sequence: 9,
                ..RotaryDecoderConfig::RUST_126M
            },
            42,
        )?;
        let ids = [257, 261, 268, 261, 262, 263, 88, 42, 258];
        let expected = (1..=ids.len())
            .map(|n| reference(&model, &ids[..n]))
            .collect::<Result<Vec<_>>>()?;
        let mut decoder = cached::Decoder::new(&model)?;
        for prefill in [1, 4, 6, ids.len()] {
            decoder.reset();
            let mut start = 0;
            for n in prefill..=ids.len() {
                let got = decoder.append(&ids[start..n])?;
                assert_eq!(got.len(), model.config().vocab);
                for (a, b) in got.iter().zip(&expected[n - 1]) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "{width} prefix={n} cached={a} graph={b}"
                    );
                }
                start = n;
            }
            assert!(decoder.append(&[0]).is_err());
        }
        decoder.reset();
        assert!(decoder.append(&[]).is_err());
        assert!(decoder.append(&[269]).is_err());
    }
    Ok(())
}

#[test]
fn sampling_repeats_with_seed_and_rejects_zero_temperature() -> Result<()> {
    let logits = [4., 4., -1000.];
    assert_eq!(choose(&logits, None)?, 0);
    let sample = |temperature| {
        let mut sampler = (temperature, StdRng::seed_from_u64(5));
        (0..32)
            .map(|_| choose(&logits, Some(&mut sampler)))
            .collect::<Result<Vec<_>>>()
    };
    let draws = sample(1.)?;
    assert_eq!(draws, sample(1.)?);
    assert!(draws.contains(&1) && draws.contains(&0) && !draws.contains(&2));
    assert!(sample(0.).is_err());
    Ok(())
}
