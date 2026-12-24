//! Finite JSONL batches for rollouts. Interactive streaming remains the default.
use super::{Generation, dataset, load, score};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Write},
    path::Path,
};
use tnsr_inference::CudaDecoder;

#[derive(clap::Args)]
pub struct Device {
    /// Use the batched FP32 CUDA cache. Reads to batch size or EOF before replying.
    #[arg(long)]
    pub cuda: bool,
    /// Maximum concurrent requests in CUDA mode.
    #[arg(long, requires = "cuda", default_value_t = 64)]
    pub batch_size: usize,
}

enum Task {
    Generate(Box<Generation>),
    Score {
        id: String,
        actions: Vec<u32>,
        temp: f64,
        scores: Vec<f64>,
    },
}
impl Task {
    fn parse(line: &str, actions: bool, vocab: usize, sequence: usize) -> Result<(Vec<u32>, Self)> {
        if !actions {
            let (prompt, g) = Generation::new(serde_json::from_str(line)?, vocab, sequence)?;
            return Ok((prompt, Self::Generate(Box::new(g))));
        }
        let req: score::Actions = serde_json::from_str(line)?;
        req.validate(vocab, sequence)?;
        Ok((
            req.prompt_ids,
            Self::Score {
                id: req.id,
                actions: req.response_ids,
                temp: req.temperature,
                scores: vec![],
            },
        ))
    }
    fn advance(&mut self, logits: &[f32]) -> Result<Option<u32>> {
        match self {
            Self::Generate(g) => g.advance(logits),
            Self::Score {
                actions,
                temp,
                scores,
                ..
            } => {
                let t = actions[scores.len()];
                scores.push(score::log_probs(logits, &[t], *temp)?[0]);
                Ok((scores.len() < actions.len()).then_some(t))
            }
        }
    }
    fn reply(self) -> Value {
        match self {
            Self::Generate(g) => g.reply(),
            Self::Score {
                id,
                actions,
                scores,
                ..
            } => json!({"version":1,"id":id,"response_ids":actions,"ref_logprobs":scores}),
        }
    }
}

pub fn batched(checkpoint: &Path, tokenizer: &Path, batch: usize, actions: bool) -> Result<()> {
    ensure!(
        (1..=128).contains(&batch),
        "CUDA batch size must be 1..=128"
    );
    let (state, model) = load(checkpoint)?;
    let cfg = model.config();
    dataset::check_tokenizer(tokenizer, &state.tokenizer_sha256, cfg.vocab)?;
    let mut lines = io::stdin().lock().lines();
    let mut output = io::stdout().lock();
    let mut decoder = None;
    let mut source = Some(model);
    loop {
        let rows = lines
            .by_ref()
            .take(batch)
            .map(|line| Task::parse(&line?, actions, cfg.vocab, state.sequence))
            .collect::<Result<Vec<_>>>()?;
        if rows.is_empty() {
            break;
        }
        let (prompts, mut tasks): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        if let Some(model) = source.take() {
            decoder = Some(CudaDecoder::new(
                cfg.base,
                model.parameters(),
                cfg.kv_heads(),
                &cfg.windows()?,
                tasks.len(),
                state.sequence,
            )?);
        }
        let prompts = prompts.iter().map(Vec::as_slice).collect::<Vec<_>>();
        decoder
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("missing decoder"))?
            .decode(&prompts, |i, v| tasks[i].advance(v))?;
        for task in tasks {
            writeln!(output, "{}", task.reply())?;
        }
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_replays_stop_and_rejects_invalid_inputs() -> Result<()> {
        let mut row = json!({"version":1,"id":"test","prompt_ids":[0,1],"response_ids":[1,2],"temperature":0.8});
        let parse = |r: &Value| Task::parse(&r.to_string(), true, 3, 4);
        let (_, mut task) = parse(&row)?;
        assert_eq!(task.advance(&[0.; 3])?, Some(1));
        assert_eq!(task.advance(&[0.; 3])?, None);
        let reply = task.reply();
        assert_eq!(reply["response_ids"], row["response_ids"]);
        let probs: Vec<f64> = serde_json::from_value(reply["ref_logprobs"].clone())?;
        assert_eq!(probs.len(), 2);
        assert!(probs.iter().all(|p| (p + 3f64.ln()).abs() < 1e-12));
        for ids in [json!([]), json!([3]), json!([1, 2, 1])] {
            row["response_ids"] = ids;
            assert!(parse(&row).is_err());
        }
        Ok(())
    }
}
