use super::*;

const TOOL: &str = r#"<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>"#;
const PLAIN: &str = "Hi 🌊! ENDsecret";
struct Fake(bool);

impl Model for Fake {
    fn prompt(&self, messages: &[(String, String)]) -> Result<Vec<u32>> {
        let reply = if messages[0].1 == "slow" {
            "slow"
        } else if messages.last().is_some_and(|(role, _)| role == "tool") {
            "Sunny"
        } else if messages[0].1.starts_with("<tools>") {
            TOOL
        } else {
            PLAIN
        };
        Ok(reply.bytes().map(u32::from).collect())
    }
    fn supports_tools(&self) -> bool {
        self.0
    }
    fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(String::from_utf8_lossy(
            &ids.iter()
                .copied()
                .map(u8::try_from)
                .collect::<Result<Vec<_>, _>>()?,
        )
        .into_owned())
    }
    fn eos(&self) -> u32 {
        256
    }
}

#[derive(Default)]
struct Session {
    script: Vec<u32>,
    position: usize,
}

impl Session {
    fn logits(&self) -> Vec<f32> {
        let token = self.script.get(self.position).copied().unwrap_or(256);
        let mut logits = vec![-1000.; 257];
        logits[usize::try_from(token).unwrap()] = 1.;
        logits
    }
}
impl TokenSession for Session {
    fn position(&self) -> usize {
        self.position
    }
    fn capacity(&self) -> usize {
        2048
    }
    fn vocab_size(&self) -> usize {
        257
    }
    fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        if prompt == [115, 108, 111, 119] {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        self.script = prompt.to_vec();
        self.position = 0;
        Ok(self.logits())
    }
    fn append(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.position += tokens.len();
        Ok(self.logits())
    }
}

fn chat() -> Value {
    json!({"messages":[{"role":"user","content":"demo"}],"stream":true,"stream_options":{"include_usage":true},"model":"test","temperature":0})
}

fn tools() -> Value {
    json!([{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])
}

fn generate(input: Value) -> Result<(Value, Vec<Value>)> {
    let chat: Chat = serde_json::from_value(input)?;
    let mut events = vec![];
    let request = Request::new(&chat, &Fake(true), 2048)?;
    let output = request.run(&Fake(true), &mut Session::default(), |v| {
        events.push(v);
        Ok(())
    })?;
    Ok((output, events))
}

#[test]
fn unicode_stops_limits_and_usage() -> Result<()> {
    let mut input = chat();
    input["stop"] = json!(["END", "discard"]);
    let (out, events) = generate(input.clone())?;
    assert_eq!(
        events.first().unwrap()["choices"][0]["delta"]["role"],
        "assistant"
    );
    assert!(events.iter().all(|e| e["id"] == out["id"]));
    let content: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "Hi 🌊! ");
    assert_eq!(events.last().unwrap()["usage"], out["usage"]);
    input["stream"] = json!(false);
    input["stream_options"] = Value::Null;
    let (plain, _) = generate(input.clone())?;
    assert_eq!(plain["choices"][0]["message"]["content"], content);
    assert_eq!(plain["usage"], out["usage"]);
    input["max_tokens"] = json!(2);
    let (short, _) = generate(input)?;
    assert_eq!(short["choices"][0]["finish_reason"], "length");
    assert_eq!(short["usage"]["completion_tokens"], 2);
    Ok(())
}

#[test]
fn tool_fragments_are_validated_and_matched() -> Result<()> {
    let mut input = chat();
    input["tools"] = tools();
    let (out, events) = generate(input.clone())?;
    let message = &out["choices"][0]["message"];
    let tool = &message["tool_calls"][0];
    let fragments: Vec<_> = events
        .iter()
        .map(|v| &v["choices"][0]["delta"]["tool_calls"][0])
        .filter(|v| !v.is_null())
        .collect();
    assert_eq!(fragments.len(), 2);
    assert_eq!(fragments[0]["id"], tool["id"]);
    assert_eq!(
        fragments[1]["function"]["arguments"],
        tool["function"]["arguments"]
    );
    assert_eq!(out["choices"][0]["finish_reason"], "tool_calls");
    let request: Chat = serde_json::from_value(input.clone())?;
    assert!(request.prompt(Fake(false).supports_tools()).is_err());
    assert!(
        request
            .call(&TOOL.replace("weather", "unknown"), "id")
            .is_err()
    );
    assert!(request.call(&TOOL.replace("city", "wrong"), "id").is_err());
    input["messages"].as_array_mut().unwrap().extend([
        message.clone(),
        json!({"role":"tool","tool_call_id":tool["id"],"content":"sunny"}),
    ]);
    let (reply, _) = generate(input.clone())?;
    assert_eq!(reply["choices"][0]["message"]["content"], "Sunny");
    input["messages"][2]["tool_call_id"] = json!("wrong");
    assert!(generate(input).is_err());
    let mut partial = chat();
    partial["tools"] = tools();
    partial["max_tokens"] = json!(20);
    assert!(generate(partial).is_err());
    Ok(())
}

#[test]
fn cancellation_and_invalid_requests() -> Result<()> {
    let mut input = chat();
    let request: Chat = serde_json::from_value(input.clone())?;
    assert!(Request::new(&request, &Fake(true), 1).is_err());
    let request = Request::new(&request, &Fake(true), 2048)?;
    let mut session = Session::default();
    let mut sent = 0;
    assert!(
        request
            .run(&Fake(true), &mut session, |_| {
                sent += 1;
                ensure!(sent < 3, "disconnected");
                Ok(())
            })
            .is_err()
    );
    assert!(session.position() < 3);
    input["top_p"] = json!(0);
    assert!(generate(input).is_err());
    Ok(())
}

#[test]
#[ignore = "set OPENAI_PYTHON and TNSR_OPENAI_CLIENT for the external SDK test"]
fn openai_client() -> Result<()> {
    let server = tiny_http::Server::http("127.0.0.1:0").map_err(anyhow::Error::from_boxed)?;
    let addr = server.server_addr();
    std::thread::spawn(move || serve(server, "test", &Fake(true), &mut Session::default(), 2));
    let status = std::process::Command::new(std::env::var("OPENAI_PYTHON")?)
        .arg(std::env::var_os("TNSR_OPENAI_CLIENT").context("missing SDK client path")?)
        .arg(format!("http://{addr}/v1"))
        .status()?;
    ensure!(status.success(), "client failed");
    Ok(())
}
