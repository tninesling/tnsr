//! Finite JSONL batches for rollouts and explicit array frames for persistent scoring.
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
    /// Use the FP32 CUDA cache. Ordinary JSONL batches read to batch size or EOF.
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
        Self::from_actions(serde_json::from_str(line)?, vocab, sequence)
    }
    fn from_actions(
        req: score::Actions,
        vocab: usize,
        sequence: usize,
    ) -> Result<(Vec<u32>, Self)> {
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BatchMode {
    Generate,
    Score,
    ScoreWorker,
}

impl BatchMode {
    fn read(
        self,
        lines: &mut impl Iterator<Item = io::Result<String>>,
        batch: usize,
        vocab: usize,
        sequence: usize,
    ) -> Result<Vec<(Vec<u32>, Task)>> {
        if self == Self::ScoreWorker {
            let Some(line) = lines.next() else {
                return Ok(Vec::new());
            };
            let requests: Vec<score::Actions> = serde_json::from_str(&line?)?;
            ensure!(
                (1..=batch).contains(&requests.len()),
                "worker expects 1..={batch} action requests"
            );
            requests
                .into_iter()
                .map(|req| Task::from_actions(req, vocab, sequence))
                .collect()
        } else {
            lines
                .take(batch)
                .map(|line| Task::parse(&line?, self == Self::Score, vocab, sequence))
                .collect()
        }
    }

    fn write(self, output: &mut impl Write, tasks: Vec<Task>) -> Result<()> {
        if self == Self::ScoreWorker {
            let frame = Value::Array(tasks.into_iter().map(Task::reply).collect());
            writeln!(output, "{frame}")?;
        } else {
            for task in tasks {
                writeln!(output, "{}", task.reply())?;
            }
        }
        output.flush()?;
        Ok(())
    }
}

pub fn batched(checkpoint: &Path, tokenizer: &Path, batch: usize, mode: BatchMode) -> Result<()> {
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
        let rows = mode.read(&mut lines, batch, cfg.vocab, state.sequence)?;
        if rows.is_empty() {
            break;
        }
        let (prompts, mut tasks): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        if let Some(model) = source.take() {
            // Only the final ordinary batch can be short. Every worker frame
            // can have a different length, including the first one.
            let capacity = if mode == BatchMode::ScoreWorker {
                batch
            } else {
                tasks.len()
            };
            decoder = Some(CudaDecoder::new(
                cfg.base,
                model.parameters(),
                cfg.kv_heads(),
                &cfg.windows()?,
                capacity,
                state.sequence,
            )?);
        }
        let prompts = prompts.iter().map(Vec::as_slice).collect::<Vec<_>>();
        decoder
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("missing decoder"))?
            .decode(&prompts, |i, v| tasks[i].advance(v))?;
        mode.write(&mut output, tasks)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_frames_keep_order_and_allow_small_first_batch() -> Result<()> {
        let row = |id: &str| json!({"version":1,"id":id,"prompt_ids":[0],"response_ids":[2],"temperature":0.8});
        let input = format!("{}\n{}\n", json!([row("a")]), json!([row("b"), row("c")]));
        let mut lines = input.as_bytes().lines();
        let mut output = Vec::new();
        let mode = BatchMode::ScoreWorker;
        for n in [1, 2] {
            let rows = mode.read(&mut lines, 2, 3, 4)?;
            assert_eq!(rows.len(), n);
            let mut tasks = Vec::new();
            for (_, mut task) in rows {
                assert_eq!(task.advance(&[0.; 3])?, None);
                tasks.push(task);
            }
            mode.write(&mut output, tasks)?;
        }
        assert!(mode.read(&mut lines, 2, 3, 4)?.is_empty());
        let replies: Vec<Value> = std::str::from_utf8(&output)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        assert_eq!(replies.len(), 2);
        assert_eq!(replies[0][0]["id"], "a");
        assert_eq!(replies[1][0]["id"], "b");
        assert_eq!(replies[1][1]["id"], "c");
        assert_eq!(replies[1][1]["response_ids"], json!([2]));
        assert_eq!(replies[1][1]["ref_logprobs"].as_array().unwrap().len(), 1);
        for invalid in [
            json!([]),
            row("a"),
            json!([row("a"), row("b"), row("c")]),
            json!([row("a"), row("")]),
        ] {
            assert!(
                mode.read(&mut invalid.to_string().as_bytes().lines(), 2, 3, 4)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn worker_requires_cuda_scoring() -> Result<()> {
        use clap::Parser;
        let command = [
            "rust_agent",
            "score-actions",
            "checkpoint",
            "tokenizer",
            "--worker",
        ];
        assert!(crate::Cli::try_parse_from(command).is_err());
        crate::Cli::try_parse_from(command.into_iter().chain(["--cuda", "--batch-size", "8"]))?;
        assert!(
            crate::Cli::try_parse_from([
                "rust_agent",
                "generate",
                "checkpoint",
                "tokenizer",
                "--cuda",
                "--worker"
            ])
            .is_err()
        );
        Ok(())
    }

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
