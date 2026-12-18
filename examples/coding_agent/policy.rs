use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs, path::Path, time::Instant};
use tnsr::nn::GptDecoder;

pub const CONTEXT: usize = 64;
// All UTF-8 bytes are literal. Control tokens cannot collide with source text.
const PREFIX: u16 = 256;
const SUFFIX: u16 = 257;
const SPAN: u16 = 258;
const ACTION: u16 = 259;
pub const END: u16 = 260;
pub const DONE: u16 = 261;
const PAD: u16 = 262;
const SOURCE_WIDTH: usize = 32;
pub const VOCAB: usize = 263;

#[derive(Deserialize)]
pub struct Problem {
    pub task: String,
    pub prefix: String,
    pub before: String,
    pub suffix: String,
}

#[derive(Deserialize)]
pub struct Example {
    #[serde(flatten)]
    pub problem: Problem,
    pub after: String,
}

impl Problem {
    pub fn prompt_len(&self, span: &str) -> usize {
        self.task.len() + (self.prefix.len() + self.suffix.len()).max(SOURCE_WIDTH) + span.len() + 4
    }

    pub fn prompt(&self, span: &str) -> Vec<u16> {
        let mut tokens = Vec::with_capacity(self.prompt_len(span));
        for (text, delimiter) in [
            (self.task.as_str(), PREFIX),
            (&self.prefix, SUFFIX),
            (&self.suffix, SPAN),
            (span, ACTION),
        ] {
            tokens.extend(text.bytes().map(u16::from));
            // Align the editable span across short snippets. Longer source is never truncated.
            if delimiter == SPAN {
                let padding = SOURCE_WIDTH.saturating_sub(self.prefix.len() + self.suffix.len());
                tokens.extend(std::iter::repeat_n(PAD, padding));
            }
            tokens.push(delimiter);
        }
        tokens
    }
}

pub fn read(path: &Path) -> Result<Vec<Example>> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut examples = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let location = || format!("{}:{}", path.display(), i + 1);
        let example: Example = serde_json::from_str(line).with_context(location)?;
        let p = &example.problem;
        ensure!(!p.task.trim().is_empty(), "{}: empty task", location());
        ensure!(
            p.before != example.after,
            "{}: expected a changed span",
            location()
        );
        ensure!(
            p.prompt_len(&p.before) + example.after.len() <= CONTEXT,
            "{}: edit exceeds {CONTEXT} input tokens",
            location()
        );
        examples.push(example);
    }
    ensure!(!examples.is_empty(), "empty dataset {}", path.display());
    Ok(examples)
}

enum Action {
    Replace(String),
    Done,
    Invalid,
}

fn predict(decoder: &mut GptDecoder, prompt: &[u16]) -> Result<Action> {
    decoder.reset()?;
    let input: Vec<usize> = prompt.iter().copied().map(usize::from).collect();
    let mut logits = decoder.decode(&input)?;
    let mut bytes = Vec::new();
    loop {
        let scores = &logits[logits.len() - VOCAB..];
        ensure!(scores.iter().all(|s| s.is_finite()), "nonfinite logits");
        let (id, _) = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .context("empty vocabulary")?;
        match u16::try_from(id)? {
            DONE if bytes.is_empty() => return Ok(Action::Done),
            END => return Ok(String::from_utf8(bytes).map_or(Action::Invalid, Action::Replace)),
            0..=255 if decoder.len() < decoder.capacity() => bytes.push(u8::try_from(id)?),
            _ => return Ok(Action::Invalid),
        }
        logits = decoder.decode(&[id])?;
    }
}

// Only the current source and instruction are observable. The reference stays in the scorer.
pub fn edit(decoder: &mut GptDecoder, problem: &Problem) -> Result<Option<String>> {
    ensure!(!problem.task.trim().is_empty(), "empty task");
    ensure!(
        problem.prompt_len(&problem.before) <= CONTEXT,
        "prompt exceeds {CONTEXT} tokens"
    );
    rollout(problem, |prompt| predict(decoder, prompt))
}

// A malformed model action counts as a failed attempt. Execution errors propagate.
fn rollout(
    problem: &Problem,
    mut next_action: impl FnMut(&[u16]) -> Result<Action>,
) -> Result<Option<String>> {
    let mut span = problem.before.clone();
    for _ in 0..3 {
        match next_action(&problem.prompt(&span))? {
            Action::Done => return Ok(Some(span)),
            Action::Replace(next) if next != span => span = next,
            _ => return Ok(None),
        }
    }
    Ok(None)
}

pub fn evaluate(decoder: &mut GptDecoder, examples: &[Example]) -> Result<()> {
    let start = Instant::now();
    let mut correct = 0;
    let mut invalid = 0;
    for example in examples {
        let p = &example.problem;
        match edit(decoder, p)? {
            Some(span) if span == example.after => correct += 1,
            Some(span) => eprintln!(
                "{} from {:?}: got {span:?}, expected {:?}",
                p.task, p.before, example.after
            ),
            None => {
                invalid += 1;
                eprintln!("{} from {:?}: invalid or unfinished", p.task, p.before);
            }
        }
    }
    println!(
        "exact_and_done={correct}/{} invalid={invalid} seconds={:.3}",
        examples.len(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn problem() -> Problem {
        Problem {
            task: "different".into(),
            prefix: "let ok = α ".into(),
            before: "==".into(),
            suffix: " β;".into(),
        }
    }

    #[test]
    fn edited_source_is_observed_before_finishing() -> Result<()> {
        let p = problem();
        let mut seen = Vec::new();
        let result = rollout(&p, |prompt| {
            seen.push(prompt.to_vec());
            Ok(if seen.len() == 1 {
                Action::Replace("!=".into())
            } else {
                Action::Done
            })
        })?;
        assert_eq!(seen, [p.prompt("=="), p.prompt("!=")]);
        assert_eq!(seen[0].len(), p.prompt_len("=="));
        assert_eq!(result.as_deref(), Some("!="));
        Ok(())
    }

    #[test]
    fn rejects_malformed_repeated_or_unfinished_edits() -> Result<()> {
        let p = problem();
        assert!(rollout(&p, |_| Ok(Action::Invalid))?.is_none());
        assert!(rollout(&p, |_| Ok(Action::Replace("==".into())))?.is_none());
        let mut turns = 0;
        assert!(
            rollout(&p, |_| {
                turns += 1;
                Ok(Action::Replace(turns.to_string()))
            })?
            .is_none()
        );
        assert_eq!(turns, 3);
        assert!(rollout(&p, |_| anyhow::bail!("executor failed")).is_err());
        Ok(())
    }
}
