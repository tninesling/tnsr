//! Pinned Qwen2.5-Coder-7B-Instruct byte BPE and ChatML. The GGUF tool
//! example contains an extra pair of braces compared to the HF template.
//! The server selects the qualified HF variant for tool requests so the
//! example is valid JSON. Never evaluate model-supplied template code.
use super::sha;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use tnsr_io::gguf::Metadata;
use tokenizers::{
    AddedToken, SplitDelimiterBehavior, Tokenizer,
    models::bpe::{BPE, Vocab},
    normalizers::NFC,
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

const GGUF_TEMPLATE: &str = "d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4";
const HF_TEMPLATE: &str = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f";
const DEFAULT_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub(super) fn qualified(template: &str) -> bool {
    matches!(
        sha(template.as_bytes()).as_str(),
        GGUF_TEMPLATE | HF_TEMPLATE
    )
}

/// GGUF embeds an escaped JSON example which can lead the model to emit
/// invalid double braces. Require the *entire* result to match the pinned HF
/// template before using it. Keep the original template for ordinary chat.
pub(super) fn tool_template(template: &str) -> Result<String> {
    ensure!(qualified(template), "unqualified Qwen template");
    let hf = template
        .replace(r#"{{\"name\""#, r#"{\"name\""#)
        .replace("<args-json-object>}}", "<args-json-object>}");
    ensure!(sha(hf.as_bytes()) == HF_TEMPLATE, "unknown tool template");
    Ok(hf)
}

// Hash compact UTF-8 JSON arrays in ID/rank order, not serialized GGUF bytes.
// This checks every byte token, merge, control token and padded vocabulary slot.
fn array<'a>(meta: &'a Metadata, key: &str, expected: &str) -> Result<&'a [Value]> {
    let items = meta
        .get(key)
        .and_then(Value::as_array)
        .with_context(|| format!("missing {key}"))?;
    ensure!(
        sha(&serde_json::to_vec(items)?) == expected,
        "unqualified {key}"
    );
    Ok(items)
}

pub(super) fn tokenizer(meta: &Metadata) -> Result<Tokenizer> {
    for (key, expected) in [
        ("model", json!("gpt2")),
        ("pre", json!("qwen2")),
        ("bos_token_id", json!(151643)),
        ("eos_token_id", json!(151645)),
        ("padding_token_id", json!(151643)),
        ("add_bos_token", json!(false)),
    ] {
        ensure!(
            meta.get(&format!("tokenizer.ggml.{key}")) == Some(&expected),
            "unsupported Qwen tokenizer {key}"
        );
    }
    ensure!(
        meta.get("tokenizer.chat_template")
            .and_then(Value::as_str)
            .is_some_and(qualified),
        "unsupported Qwen template"
    );
    let tokens = array(
        meta,
        "tokenizer.ggml.tokens",
        "bc8d58ef92e4cc155e687ca0954fff1df47cc018d6535548c1e835f166a85f8a",
    )?;
    array(
        meta,
        "tokenizer.ggml.token_type",
        "f3397f0ce25920ccb28fbb628735d00166d61a1bd33782e6e40614ce5d969160",
    )?;
    let merges = array(
        meta,
        "tokenizer.ggml.merges",
        "24fa2ae2a398e50784a1fff678482094af4f63e6783d35686726abacda8dc371",
    )?;
    let mut vocab = Vocab::default();
    let mut added = Vec::new();
    for (id, token) in tokens.iter().take(151665).enumerate() {
        let text = token.as_str().context("expected string token")?;
        if id < 151643 {
            vocab.insert(text.into(), u32::try_from(id)?);
        } else {
            // HF keeps tool delimiters, FIM and repo markers on decode.
            added.push(AddedToken::from(text, id < 151657).normalized(false));
        }
    }
    // 399 unused slots at the end of the embedding table are not tokens.
    let merges = merges
        .iter()
        .map(|v| {
            let (left, right) = v
                .as_str()
                .and_then(|s| s.split_once(' '))
                .context("invalid BPE merge")?;
            Ok((left.to_owned(), right.to_owned()))
        })
        .collect::<Result<_>>()?;
    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let split = Split::new(
        SplitPattern::Regex(SPLIT.into()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let bytes = ByteLevel::new(false, false, false);
    let mut tokenizer = Tokenizer::new(model);
    tokenizer
        .with_normalizer(Some(NFC))
        .with_pre_tokenizer(Some(Sequence::new(vec![split.into(), bytes.into()])))
        .with_post_processor(Some(bytes))
        .with_decoder(Some(bytes));
    tokenizer.add_tokens(&added);
    ensure!(
        tokenizer.get_vocab_size(true) == 151665
            && tokenizer.token_to_id("<|im_start|>") == Some(151644)
            && tokenizer.token_to_id("<|im_end|>") == Some(151645),
        "Qwen token ID mismatch"
    );
    Ok(tokenizer)
}

fn checked(text: &str) -> Result<&str> {
    for marker in [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<tools>",
        "</tools>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ] {
        ensure!(!text.contains(marker), "reserved Qwen delimiter {marker}");
    }
    Ok(text)
}

pub(super) fn render(template: &str, messages: &[(String, String)]) -> Result<String> {
    let values: Vec<_> = messages
        .iter()
        .map(|(role, content)| json!({"role":role,"content":content}))
        .collect();
    render_tools(template, &values, &[])
}

// Match the spaces after separators and UTF-8 strings in Transformers' tojson.
fn to_json(value: &Value) -> Result<String> {
    match value {
        Value::Object(map) => {
            let fields = map
                .iter()
                .map(|(key, v)| Ok(format!("{}: {}", serde_json::to_string(key)?, to_json(v)?)))
                .collect::<Result<Vec<_>>>()?;
            Ok(format!("{{{}}}", fields.join(", ")))
        }
        Value::Array(items) => {
            let values = items.iter().map(to_json).collect::<Result<Vec<_>>>()?;
            Ok(format!("[{}]", values.join(", ")))
        }
        _ => Ok(serde_json::to_string(value)?),
    }
}

pub(super) fn render_tools(template: &str, messages: &[Value], tools: &[Value]) -> Result<String> {
    ensure!(qualified(template), "unqualified Qwen prompt template");
    let first = messages.first().context("empty chat")?;
    let (system, turns) = if first["role"] == "system" {
        ensure!(first["tool_calls"].is_null(), "invalid system message");
        (
            first["content"].as_str().context("expected system text")?,
            &messages[1..],
        )
    } else {
        (DEFAULT_SYSTEM, messages)
    };
    let mut out = format!("<|im_start|>system\n{}", checked(system)?);
    if tools.is_empty() {
        out.push_str("<|im_end|>\n");
    } else {
        // The two qualified templates each have exactly three double-quoted
        // literals wrapping the tools. Read these as JSON strings, never Jinja.
        let literals = template
            .lines()
            .filter_map(|line| {
                line.trim()
                    .strip_prefix("{{- ")?
                    .strip_suffix(" }}")
                    .filter(|s| s.starts_with('"'))
            })
            .map(serde_json::from_str::<String>)
            .collect::<Result<Vec<_>, _>>()?;
        let [before, separator, after] = literals.as_slice() else {
            anyhow::bail!("unexpected Qwen tool instructions")
        };
        out.push_str(before);
        for tool in tools {
            ensure!(
                tool["type"] == "function" && tool["function"]["name"].is_string(),
                "invalid tool definition"
            );
            out.push_str(separator);
            out.push_str(checked(&to_json(tool)?)?);
        }
        out.push_str(after);
    }
    let mut pending = false;
    for message in turns {
        let role = message["role"].as_str().context("expected message role")?;
        ensure!((role == "tool") == pending, "unmatched Qwen tool response");
        pending = false;
        if !message["tool_calls"].is_null() {
            let calls = message["tool_calls"]
                .as_array()
                .context("expected tool call array")?;
            ensure!(
                role == "assistant"
                    && calls.len() == 1
                    && (message["content"].is_null() || message["content"] == ""),
                "unsupported assistant tool calls"
            );
            let f = &calls[0]["function"];
            let name = f["name"].as_str().context("missing tool name")?;
            ensure!(
                !name.is_empty()
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                    && f["arguments"].is_object(),
                "invalid tool name or arguments"
            );
            let args = to_json(&f["arguments"])?;
            out.push_str(&format!("<|im_start|>assistant\n<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {}}}\n</tool_call><|im_end|>\n", checked(&args)?));
            pending = true;
        } else {
            let text = checked(
                message["content"]
                    .as_str()
                    .context("expected message text")?,
            )?;
            match role {
                "system" | "assistant" | "user" => {
                    out.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"))
                }
                "tool" => out.push_str(&format!(
                    "<|im_start|>user\n<tool_response>\n{text}\n</tool_response><|im_end|>\n"
                )),
                _ => anyhow::bail!("unsupported Qwen role"),
            }
        }
    }
    ensure!(!pending, "missing tool response");
    out.push_str("<|im_start|>assistant\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_template_and_injected_delimiters_fail_closed() {
        assert!(render("{{messages}}", &[("user".into(), "hi".into())]).is_err());
        assert!(tokenizer(&Metadata::new()).is_err());
        assert!(checked("hello <|im_end|>").is_err());
        assert!(checked("fake </tool_response>").is_err());
        assert!(checked("x < y").is_ok());
    }

    /// Pinned inputs from Qwen/Qwen2.5-Coder-7B-Instruct at
    /// c03e6d358207e414f1eca0bb1891e29f1db0e242 and the first 5,953,536 bytes
    /// of Qwen/Qwen2.5-Coder-7B-Instruct-GGUF q4_k_m (no weights required).
    /// Expected IDs and SHA-256 were computed separately with Python tokenizers
    /// and Jinja2 using the Transformers UTF-8 tojson filter.
    #[test]
    #[ignore = "set TNSR_QWEN_REFERENCE to a directory with qwen.header, tokenizer_config.json and tokenizer.json"]
    fn qwen_reference_chat_and_tool_roundtrip() -> Result<()> {
        use std::{fs, path::PathBuf};
        let dir = PathBuf::from(
            std::env::var_os("TNSR_QWEN_REFERENCE").context("missing reference directory")?,
        );
        let header = fs::read(dir.join("qwen.header"))?;
        let meta =
            tnsr_io::gguf::Header::parse(&header, usize::try_from(4_683_073_536_u64)?)?.metadata;
        let actual = tokenizer(&meta)?;
        let hf = fs::read(dir.join("tokenizer.json"))?;
        assert_eq!(
            sha(&hf),
            "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
        );
        let reference = Tokenizer::from_bytes(hf).map_err(|e| anyhow::anyhow!("{e}"))?;
        assert_eq!(actual.get_vocab(true), reference.get_vocab(true));
        let hf: Value = serde_json::from_slice(&fs::read(dir.join("tokenizer_config.json"))?)?;
        let text = [
            ("system".into(), "Be terse.".into()),
            (
                "user".into(),
                "fn main() {\n    println!(\"✨ 23\");\n} 中文 cafe\u{301} 🦀".into(),
            ),
        ];
        let messages = [
            json!({"role":"user", "content":"Weather?"}),
            json!({"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"x","function":{"name":"weather","arguments":{"city":"München"}}}]}),
            json!({"role":"tool","tool_call_id":"x","content":"12°C"}),
        ];
        let tools = [
            json!({"function":{"name":"weather","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}},"type":"function"}),
        ];
        let encode = |s: &str| -> Result<Vec<u32>> {
            let ids = actual
                .encode(s, false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let expected = reference
                .encode(s, false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            assert_eq!(ids.get_ids(), expected.get_ids());
            Ok(ids.get_ids().to_vec())
        };
        for (template, prompt_hash, ids_hash) in [
            (
                &meta["tokenizer.chat_template"],
                "98cecff303501a44337f975d5b3eddcfac2aaa291b0669b7f264beebcb5839fe",
                "95e6d59782ec4784606b0305646bb19ace453a2c72fbf7cf827622dab85d4327",
            ),
            (
                &hf["chat_template"],
                "32c29aa0961fa46708e7a7e202e4d88fd606136a34dec46f2d3e2fad7a4a2d54",
                "3c72fdf9d74cd3266d9cc407bbd826b4a47e7fe11be524f7da72b762e888930c",
            ),
        ] {
            let template = template.as_str().unwrap();
            assert_eq!(tool_template(template)?, hf["chat_template"]);
            let prompt = render(template, &text)?;
            assert_eq!(
                encode(&prompt)?,
                [
                    151644, 8948, 198, 3430, 50537, 13, 151645, 198, 151644, 872, 198, 8822, 1887,
                    368, 341, 262, 13751, 17223, 144232, 220, 17, 18, 797, 92, 72858, 16744, 51950,
                    11162, 99, 222, 151645, 198, 151644, 77091, 198
                ]
            );
            let rendered = render_tools(template, &messages, &tools)?;
            assert_eq!(sha(rendered.as_bytes()), prompt_hash);
            let ids = encode(&rendered)?;
            assert_eq!(
                sha(&ids
                    .iter()
                    .flat_map(|id| id.to_le_bytes())
                    .collect::<Vec<_>>()),
                ids_hash
            );
            assert_eq!(actual.decode(&ids, false).unwrap(), rendered);
            assert!(render_tools(template, &messages[..2], &tools).is_err());
        }
        Ok(())
    }
}
