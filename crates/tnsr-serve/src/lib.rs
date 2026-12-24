//! Local Chat Completions with a single resident decoder and bounded admission.
mod http;
mod protocol;
use anyhow::{Context, Result, ensure};
pub use http::serve;
use protocol::{Chat, OPEN};
use rand::Rng;
use serde_json::{Value, json};
use tnsr_inference::TokenSession;

/// Template and tokenizer adapter. The JSON function-call framing is opt-in.
pub trait Model {
    fn prompt(&self, messages: &[(String, String)]) -> Result<Vec<u32>>;
    fn decode(&self, ids: &[u32]) -> Result<String>;
    fn eos(&self) -> u32;
    fn vocabulary(&self) -> usize {
        usize::MAX
    }
    fn structured_prompt(&self, _messages: &[Value], _tools: &[Value]) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }
    fn supports_tools(&self) -> bool {
        false
    }
}

fn sample(logits: &[f32], temperature: f64, top_p: f64) -> Result<u32> {
    ensure!(
        !logits.is_empty() && logits.iter().all(|x| x.is_finite()),
        "invalid logits"
    );
    let best = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .context("empty logits")?
        .0;
    if temperature == 0. {
        return Ok(u32::try_from(best)?);
    }
    let mut mass: Vec<_> = logits
        .iter()
        .enumerate()
        .map(|(i, x)| {
            (
                i,
                ((f64::from(*x) - f64::from(logits[best])) / temperature).exp(),
            )
        })
        .collect();
    if top_p < 1. {
        mass.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    }
    let cutoff = top_p * mass.iter().map(|(_, p)| p).sum::<f64>();
    let mut total = 0.;
    for (_, p) in &mass {
        total += p;
        if total >= cutoff {
            break;
        }
    }
    let mut draw = rand::rng().random_range(0.0..total);
    for (i, p) in mass {
        if draw < p {
            return Ok(u32::try_from(i)?);
        }
        draw -= p;
    }
    Ok(u32::try_from(best)?)
}

/// Retain any suffix that may be the start of a stop spanning two chunks.
fn visible<'a>(text: &'a str, stops: &[&str], done: bool) -> (&'a str, bool) {
    if let Some(i) = stops.iter().filter_map(|s| text.find(s)).min() {
        return (&text[..i], true);
    }
    if done {
        return (text, false);
    }
    let text = text.trim_end_matches('\u{fffd}');
    let mut n = text.len();
    for stop in stops {
        for (i, _) in stop.char_indices().skip(1) {
            if text.ends_with(&stop[..i]) {
                n = n.min(text.len() - i);
            }
        }
    }
    (&text[..n], false)
}

struct Request<'a> {
    chat: &'a Chat,
    id: String,
    created: u64,
    budget: usize,
    tokens: Vec<u32>,
}

impl<'a> Request<'a> {
    fn new(chat: &'a Chat, model: &impl Model, capacity: usize) -> Result<Self> {
        let messages = chat.prompt(model.supports_tools())?;
        chat.stops()?;
        let structured = if model.supports_tools() {
            let (turns, tools) = chat.structured()?;
            model.structured_prompt(&turns, tools)?
        } else {
            None
        };
        let tokens = match structured {
            Some(tokens) => tokens,
            None => model.prompt(&messages)?,
        };
        let budget = chat.max_tokens.unwrap_or(128);
        ensure!(
            !tokens.is_empty()
                && budget > 0
                && tokens
                    .len()
                    .checked_add(budget)
                    .is_some_and(|n| n <= capacity),
            "invalid token budget or context length"
        );
        Ok(Self {
            chat,
            id: format!("chatcmpl-{:032x}", rand::random::<u128>()),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_secs(),
            budget,
            tokens,
        })
    }

    fn response(&self, choices: Value) -> Value {
        let object = if self.chat.stream {
            "chat.completion.chunk"
        } else {
            "chat.completion"
        };
        json!({
            "id": self.id, "model": self.chat.model, "created": self.created,
            "object": object, "choices": choices
        })
    }

    fn run(
        &self,
        model: &impl Model,
        session: &mut impl TokenSession,
        mut emit: impl FnMut(Value) -> Result<()>,
    ) -> Result<Value> {
        let chat = self.chat;
        let stops = chat.stops()?;
        let mut chunk = |delta: Value, finish: Option<&str>| -> Result<()> {
            if chat.stream {
                emit(self.response(json!([{"index":0,"delta":delta,"finish_reason":finish}])))?;
            }
            Ok(())
        };
        chunk(json!({"role":"assistant","content":""}), None)?;
        let mut logits = session.prefill(&self.tokens)?;
        let mut generated = vec![];
        let mut content = String::new();
        let mut finish = "length";
        let mut call = None;
        for step in 1..=self.budget {
            let token = sample(
                &logits[..logits.len().min(model.vocabulary())],
                chat.temperature.unwrap_or(1.),
                chat.top_p.unwrap_or(1.),
            )?;
            generated.push(token);
            let eos = token == model.eos();
            let text = model.decode(&generated[..step - usize::from(eos)])?;
            let done = eos || step == self.budget;
            let (safe, stopped) = visible(&text, &stops, done);
            let tool = chat.allow_calls()
                && (safe.starts_with(OPEN) || (!safe.is_empty() && OPEN.starts_with(safe)));
            if tool {
                if done || stopped || safe.trim_end().ends_with("</tool_call>") {
                    let value = chat.call(safe, &format!("call_{:016x}", rand::random::<u64>()))?;
                    let mut first = value.clone();
                    first["index"] = json!(0);
                    first["function"]["arguments"] = json!("");
                    chunk(json!({"tool_calls":[first]}), None)?;
                    chunk(
                        json!({"tool_calls":[{"index":0,"function":{"arguments":value["function"]["arguments"]}}]}),
                        None,
                    )?;
                    call = Some(value);
                    finish = "tool_calls";
                    break;
                }
            } else {
                let delta = safe
                    .strip_prefix(&content)
                    .context("nonincremental decoder")?;
                if !delta.is_empty() {
                    chunk(json!({"content":delta}), None)?;
                    content.push_str(delta);
                }
            }
            if stopped || eos {
                finish = "stop";
                break;
            }
            if !done {
                logits = session.append(&[token])?;
            }
        }
        chunk(json!({}), Some(finish))?;
        let usage = json!({
            "prompt_tokens": self.tokens.len(),
            "completion_tokens": generated.len(),
            "total_tokens": self.tokens.len() + generated.len(),
        });
        if chat.stream && chat.usage() {
            let mut tail = self.response(json!([]));
            tail["usage"] = usage.clone();
            emit(tail)?;
        }
        let message = if let Some(value) = call {
            json!({"role":"assistant","content":null,"tool_calls":[value]})
        } else {
            json!({"role":"assistant","content":content})
        };
        let mut response =
            self.response(json!([{"index":0,"message":message,"finish_reason":finish}]));
        response["usage"] = usage;
        Ok(response)
    }
}

#[cfg(test)]
mod tests;
