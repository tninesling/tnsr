//! Text-only Chat Completions. Qualified engines may select the JSON call
//! template. Calls are data for the client, never executable server actions.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Chat {
    pub model: String,
    messages: Vec<Message>,
    #[serde(default)]
    pub stream: bool,
    stream_options: Option<StreamOptions>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    #[serde(alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    n: Option<u8>,
    stop: Option<Value>,
    #[serde(default)]
    tools: Vec<Value>,
    tool_choice: Option<String>,
    parallel_tool_calls: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: Option<String>,
    tool_call_id: Option<String>,
    tool_calls: Option<Vec<Value>>,
}

pub const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

impl Chat {
    pub fn usage(&self) -> bool {
        self.stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage)
    }

    pub fn stops(&self) -> Result<Vec<&str>> {
        let stops = match &self.stop {
            None => return Ok(vec![]),
            Some(Value::String(s)) => vec![s.as_str()],
            Some(Value::Array(list)) => list
                .iter()
                .map(|s| s.as_str().context("invalid stop string"))
                .collect::<Result<_>>()?,
            _ => anyhow::bail!("invalid stop"),
        };
        ensure!(
            (1..=4).contains(&stops.len()) && stops.iter().all(|s| (1..=1024).contains(&s.len())),
            "expected one to four non-empty stops of at most 1024 bytes"
        );
        Ok(stops)
    }

    pub fn allow_calls(&self) -> bool {
        !self.tools.is_empty() && self.tool_choice.as_deref() != Some("none")
    }

    pub fn prompt(&self, qualified: bool) -> Result<Vec<(String, String)>> {
        ensure!(
            self.n.unwrap_or(1) == 1 && !self.messages.is_empty(),
            "expected one choice and nonempty messages"
        );
        ensure!(
            self.stream || self.stream_options.is_none(),
            "stream_options requires stream"
        );
        ensure!(
            (0.0..=2.0).contains(&self.temperature.unwrap_or(1.)),
            "invalid temperature"
        );
        let p = self.top_p.unwrap_or(1.);
        ensure!(p > 0. && p <= 1., "invalid top_p");
        ensure!(
            matches!(self.tool_choice.as_deref(), None | Some("auto" | "none"))
                && self.parallel_tool_calls != Some(true),
            "unsupported tool choice"
        );
        ensure!(
            qualified
                || (self.tools.is_empty()
                    && self.tool_choice.is_none()
                    && self.parallel_tool_calls.is_none()),
            "model has no qualified tool template"
        );
        let mut names = std::collections::HashSet::new();
        for tool in &self.tools {
            let name = tool["function"]["name"]
                .as_str()
                .context("missing function name")?;
            ensure!(
                tool["type"] == "function"
                    && (1..=64).contains(&name.len())
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                    && names.insert(name),
                "invalid or duplicate function"
            );
            let schema = &tool["function"]["parameters"];
            ensure!(
                schema["type"] == "object" && schema["properties"].is_object(),
                "expected object parameters"
            );
            ensure!(
                schema
                    .as_object()
                    .is_some_and(|s| s.keys().all(|k| matches!(
                        k.as_str(),
                        "type" | "properties" | "required" | "additionalProperties"
                    )))
                    && schema
                        .get("additionalProperties")
                        .is_none_or(|v| v == false),
                "unsupported tool schema"
            );
            for spec in schema["properties"]
                .as_object()
                .context("missing properties")?
                .values()
            {
                ensure!(
                    matches!(
                        spec["type"].as_str(),
                        Some("string" | "integer" | "number" | "boolean")
                    ) && spec
                        .as_object()
                        .is_some_and(|obj| obj.keys().all(|s| s == "type" || s == "description")),
                    "unsupported property schema"
                );
            }
            if let Some(required) = schema.get("required") {
                ensure!(
                    required.as_array().is_some_and(|keys| keys.iter().all(|k| k
                        .as_str()
                        .is_some_and(|name| schema["properties"].get(name).is_some()))),
                    "invalid required properties"
                );
            }
        }
        let mut messages = vec![];
        if self.allow_calls() {
            messages.push((
                "system".into(),
                format!("<tools>{}</tools>", serde_json::to_string(&self.tools)?),
            ));
        }
        let mut pending = None;
        for m in &self.messages {
            ensure!(
                (m.role == "tool") == pending.is_some() && m.tool_call_id.as_deref() == pending,
                "unmatched tool result"
            );
            pending = None;
            let content = if let Some(calls) = &m.tool_calls {
                ensure!(
                    qualified
                        && m.role == "assistant"
                        && calls.len() == 1
                        && m.content.as_deref().is_none_or(str::is_empty),
                    "unexpected tool calls"
                );
                let call = &calls[0];
                ensure!(call["type"] == "function", "unsupported tool type");
                pending = Some(
                    call["id"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .context("missing tool call ID")?,
                );
                let name = &call["function"]["name"];
                let args: Value = serde_json::from_str(
                    call["function"]["arguments"]
                        .as_str()
                        .context("missing tool arguments")?,
                )?;
                self.validate(name, &args)?;
                format!("{OPEN}{}{CLOSE}", json!({"name":name,"arguments":args}))
            } else {
                ensure!(
                    matches!(m.role.as_str(), "user" | "system" | "assistant" | "tool"),
                    "unsupported role"
                );
                m.content.clone().context("expected text content")?
            };
            messages.push((m.role.clone(), content));
        }
        ensure!(pending.is_none(), "missing tool result");
        Ok(messages)
    }

    /// Call after prompt() has checked the schema and call/result pairing.
    pub fn structured(&self) -> Result<(Vec<Value>, &[Value])> {
        let mut messages = Vec::new();
        for message in &self.messages {
            let mut m = serde_json::to_value(message)?;
            if let Some(calls) = m["tool_calls"].as_array_mut() {
                for call in calls {
                    let args = &mut call["function"]["arguments"];
                    *args = serde_json::from_str(args.as_str().context("missing arguments")?)?;
                }
            }
            messages.push(m);
        }
        Ok((messages, if self.allow_calls() { &self.tools } else { &[] }))
    }

    fn validate(&self, name: &Value, args: &Value) -> Result<()> {
        let tool = self
            .tools
            .iter()
            .find(|t| t["function"]["name"] == *name)
            .context("unknown tool")?;
        let schema = &tool["function"]["parameters"];
        let args = args.as_object().context("expected tool argument object")?;
        if let Some(keys) = schema["required"].as_array() {
            for key in keys {
                ensure!(
                    args.contains_key(key.as_str().context("invalid parameter")?),
                    "missing required argument"
                );
            }
        }
        for (k, v) in args {
            ensure!(
                match schema["properties"][k]["type"].as_str() {
                    Some("string") => v.is_string(),
                    Some("boolean") => v.is_boolean(),
                    Some("number") => v.is_number(),
                    Some("integer") => v.is_i64() || v.is_u64(),
                    _ => false,
                },
                "unknown or invalid argument"
            );
        }
        Ok(())
    }

    pub fn call(&self, text: &str, id: &str) -> Result<Value> {
        let body = text
            .strip_prefix(OPEN)
            .and_then(|s| s.trim_end().strip_suffix(CLOSE))
            .context("incomplete tool call")?;
        let call: Value = serde_json::from_str(body)?;
        self.validate(&call["name"], &call["arguments"])?;
        Ok(
            json!({"id":id,"type":"function","function":{"name":call["name"],"arguments":call["arguments"].to_string()}}),
        )
    }
}
