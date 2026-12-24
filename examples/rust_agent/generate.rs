use tnsr_inference as cached;
#[cfg(feature = "cuda")]
mod batch;
mod score;
use super::{dataset, load};
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
pub use batch::{BatchMode, Device, batched};
use rand::{
    SeedableRng,
    distr::{Distribution, weighted::WeightedIndex},
    rngs::StdRng,
};
pub use score::{score_actions, score_next, score_targets};
use serde::Deserialize;
use std::{
    collections::HashMap,
    io::{self, BufRead, Write},
    path::Path,
};
use tnsr::{
    Executor, SimpleExecutor,
    tensor::{IndexTensor, ValueDType},
};
use tnsr_lm::Decoder as RotaryDecoder;

#[derive(Deserialize)]
struct Request {
    version: u32,
    id: String,
    prompt_ids: Vec<u32>,
    max_new_tokens: usize,
    stop_ids: Vec<u32>,
    sampling: Option<Sampling>,
    /// Include all sampled actions and log probabilities, even the hidden stop token.
    #[serde(default)]
    return_logprobs: bool,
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

fn cache(model: &RotaryDecoder) -> Result<cached::Decoder> {
    let cfg = model.config();
    cached::Decoder::from_grouped_parameters(
        cfg.base,
        model.parameters(),
        cfg.kv_heads(),
        &cfg.windows()?,
    )
}

enum Backend {
    Reference(Box<RotaryDecoder>),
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
    let (mut ids, mut state) = Generation::new(request, vocab, sequence)?;
    let mut first = true;
    loop {
        let values = match backend {
            Backend::Reference(model) => reference(model, &ids)?,
            Backend::Cached(decoder) if first => decoder.prefill(&ids)?,
            Backend::Cached(decoder) => decoder.append(&ids[ids.len() - 1..])?,
        };
        let Some(token) = state.advance(&values)? else {
            break;
        };
        ids.push(token);
        first = false;
    }
    Ok(state.reply())
}

struct Generation {
    id: String,
    stop: Vec<u32>,
    limit: usize,
    trace: bool,
    sampler: Option<(f64, StdRng)>,
    generated: Vec<u32>,
    response: Vec<u32>,
    logprobs: Vec<f64>,
}
impl Generation {
    fn new(request: Request, vocab: usize, sequence: usize) -> Result<(Vec<u32>, Self)> {
        let ids = &request.prompt_ids;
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
        ensure!(
            !request.return_logprobs || request.sampling.is_some(),
            "behavior log probabilities require sampling"
        );

        let sampler = request
            .sampling
            .map(|s| (s.temperature, StdRng::seed_from_u64(s.seed)));
        Ok((
            request.prompt_ids,
            Self {
                sampler,
                id: request.id,
                stop: request.stop_ids,
                limit: request.max_new_tokens,
                trace: request.return_logprobs,
                generated: vec![],
                response: vec![],
                logprobs: vec![],
            },
        ))
    }
    fn advance(&mut self, values: &[f32]) -> Result<Option<u32>> {
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite logits");
        let token = u32::try_from(choose(values, self.sampler.as_mut())?)?;
        if self.trace {
            let temp = self.sampler.as_ref().context("sampling required")?.0;
            self.logprobs
                .push(score::log_probs(values, &[token], temp)?[0]);
            self.response.push(token);
        }
        if self.stop.contains(&token) {
            return Ok(None);
        }
        self.generated.push(token);
        Ok((self.generated.len() < self.limit).then_some(token))
    }
    fn reply(self) -> serde_json::Value {
        let mut reply =
            serde_json::json!({"version":1,"id":self.id,"generated_ids":self.generated});
        if self.trace {
            reply["response_ids"] = serde_json::json!(self.response);
            reply["old_logprobs"] = serde_json::json!(self.logprobs);
        }
        reply
    }
}

pub fn serve(checkpoint: &Path, tokenizer: &Path, cached: bool) -> Result<()> {
    let (state, model) = load(checkpoint)?;
    dataset::check_tokenizer(tokenizer, &state.tokenizer_sha256, model.config().vocab)?;
    let vocab = model.config().vocab;
    let mut backend = if cached {
        let packed = cache(&model)?;
        drop(model);
        Backend::Cached(Box::new(packed))
    } else {
        Backend::Reference(Box::new(model))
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
        return_logprobs: false,
    };
    let mut backend = Backend::Reference(Box::new(model));
    let reply = generate(&mut backend, 269, 3, req(vec![]))?;
    let ids: Vec<u32> = serde_json::from_value(reply["generated_ids"].clone())?;
    assert_eq!(ids.len(), 1);
    assert_eq!(
        generate(&mut backend, 269, 3, req(ids))?["generated_ids"],
        serde_json::json!([])
    );
    assert!(generate(&mut backend, 269, 2, req(vec![])).is_err());
    let mut sampled = req((0..269).collect());
    sampled.return_logprobs = true;
    sampled.sampling = Some(Sampling {
        temperature: 0.8,
        seed: 42,
    });
    let logits = match &backend {
        Backend::Reference(model) => reference(model, &sampled.prompt_ids)?,
        _ => unreachable!(),
    };
    let stopped = generate(&mut backend, 269, 3, sampled)?;
    assert_eq!(stopped["generated_ids"], serde_json::json!([]));
    let actions: Vec<usize> = serde_json::from_value(stopped["response_ids"].clone())?;
    let logs: Vec<f64> = serde_json::from_value(stopped["old_logprobs"].clone())?;
    assert_eq!((actions.len(), logs.len()), (1, 1));
    let p = |i: usize| (f64::from(logits[i]) / 0.8).exp();
    let expected = p(actions[0]) / (0..269).map(p).sum::<f64>();
    assert!((logs[0].exp() - expected).abs() < 1e-10);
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
        let mut decoder = cache(&model)?;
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

/// Exercise serialization and both executors together, including ring wraparound.
#[test]
fn hybrid_grouped_cache_matches_full_prefixes() -> Result<()> {
    use tnsr::nn::{LayerLoop, RotaryDecoderConfig};
    use tnsr_lm::{Attention, ModelConfig};
    for kv_heads in [None, Some(1), Some(2)] {
        let config = ModelConfig {
            base: RotaryDecoderConfig {
                vocab: 23,
                width: 16,
                heads: 4,
                layers: 3,
                hidden: 32,
                max_sequence: 12,
                layer_loop: Some(LayerLoop {
                    start: 0,
                    end: 1,
                    repeats: 2,
                }),
                ..RotaryDecoderConfig::RUST_126M
            },
            attention: Attention {
                window: Some(3),
                global_every: Some(2),
                kv_heads,
            },
        };
        let source = RotaryDecoder::new(config, 17)?;
        let model = RotaryDecoder::from_parameters(
            serde_json::from_value(serde_json::to_value(source.config())?)?,
            source.parameters().clone(),
        )?;
        let mut cached = cache(&model)?;
        let ids = [2, 7, 1, 5, 6, 4, 8, 5, 11, 8];
        for n in 1..=ids.len() {
            let expected = reference(&model, &ids[..n])?;
            let actual = cached.append(&ids[n - 1..n])?;
            assert_eq!(actual.len(), expected.len());
            for (x, y) in expected.iter().zip(actual) {
                assert!((x - y).abs() < 2e-5, "{kv_heads:?} at {n}: {x} != {y}");
            }
            assert_eq!(cached.cache_bytes(), config.kv_elements(n)? * 4);
        }
    }
    Ok(())
}
