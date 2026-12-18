use super::{dataset, load};
use anyhow::{Context, Result, ensure};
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
}

fn generate(model: &RotaryDecoder, sequence: usize, request: Request) -> Result<serde_json::Value> {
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
            .all(|&i| (i as usize) < model.config().vocab),
        "out of range ID"
    );
    for _ in 0..request.max_new_tokens {
        let input = IndexTensor::constant(ids.clone(), vec![1, ids.len()])?;
        let logits = model
            .forward(input, ValueDType::F32)?
            .narrow(1, ids.len() - 1, 1);
        let values = SimpleExecutor::new().execute(&logits.into(), HashMap::new())?;
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite logits");
        let token = values
            .iter()
            .enumerate()
            .rev()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .context("empty logits")?
            .0;
        let token = u32::try_from(token)?;
        if request.stop_ids.contains(&token) {
            break;
        }
        ids.push(token);
    }
    Ok(serde_json::json!({"version":1,"id":request.id,"generated_ids":&ids[n..]}))
}

pub fn serve(checkpoint: &Path, tokenizer: &Path) -> Result<()> {
    let (state, model) = load(checkpoint)?;
    dataset::check_tokenizer(tokenizer, &state.tokenizer_sha256, model.config().vocab)?;
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let reply = generate(&model, state.sequence, serde_json::from_str(&line?)?)?;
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
    };
    let reply = generate(&model, 3, req(vec![]))?;
    let ids: Vec<u32> = serde_json::from_value(reply["generated_ids"].clone())?;
    assert_eq!(ids.len(), 1);
    assert_eq!(
        generate(&model, 3, req(ids))?["generated_ids"],
        serde_json::json!([])
    );
    assert!(generate(&model, 2, req(vec![])).is_err());
    Ok(())
}
