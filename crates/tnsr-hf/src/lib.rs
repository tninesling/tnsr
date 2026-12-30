//! Local-only CPU and optional packed CUDA inference. No Hub access or remote model code.
mod backend;
pub use backend::SessionArgs;
mod export;
mod gguf;
mod inspect;
pub use inspect::inspect;
mod native;
mod ptq;
pub use ptq::{Quantize, Score, quantize, score};
pub use tnsr_io::gguf::Quantization;
pub mod qat;
mod qwen;
use anyhow::{Context, Result, ensure};
pub use export::{export_gguf, export_gguf_with_format, export_hf};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path};
use tnsr_core::parameters::NamedParameters;
use tnsr_inference::Decoder;
use tnsr_io::TensorMap;
use tnsr_lm::ModelSpec;
use tnsr_nn::RotaryDecoderConfig;
use tokenizers::Tokenizer;

#[derive(Deserialize)]
struct Config {
    model_type: String,
    hidden_act: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    num_hidden_layers: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    tie_word_embeddings: bool,
    eos_token_id: u32,
    #[serde(default)]
    attention_bias: Option<bool>,
}

fn parse_config(value: &Value) -> Result<(ModelSpec, u32)> {
    let c: Config = serde_json::from_value(value.clone())?;
    let qwen = c.model_type == "qwen2";
    ensure!(
        (qwen || c.model_type == "llama")
            && c.hidden_act == "silu"
            && c.attention_bias.is_none_or(|v| v == qwen),
        "unsupported architecture or activation"
    );
    for flag in ["rope_interleaved", "mlp_bias", "use_sliding_window"] {
        ensure!(
            value[flag].is_null() || value[flag] == false,
            "unsupported {flag}"
        );
    }
    ensure!(
        value["rope_scaling"].is_null()
            && (value["sliding_window"].is_null() || value["use_sliding_window"] == false),
        "unsupported RoPE scaling or sliding window"
    );
    let config = RotaryDecoderConfig {
        vocab: c.vocab_size,
        layers: c.num_hidden_layers,
        layer_loop: None,
        width: c.hidden_size,
        head_dim: None,
        heads: c.num_attention_heads,
        hidden: c.intermediate_size,
        max_sequence: c.max_position_embeddings,
        theta: c.rope_theta,
        epsilon: c.rms_norm_eps,
    };
    let spec = ModelSpec {
        config,
        kv_heads: c.num_key_value_heads,
        tied: c.tie_word_embeddings,
        qkv_bias: qwen,
    };
    spec.bindings()?;
    ensure!(
        value["head_dim"].is_null() || value["head_dim"] == config.width / config.heads,
        "custom head dimension"
    );
    ensure!(
        usize::try_from(c.eos_token_id)? < config.vocab,
        "EOS out of range"
    );
    Ok((spec, c.eos_token_id))
}

fn json(path: &Path) -> Result<Value> {
    tnsr_io::parse_json(&fs::read(path).with_context(|| format!("read {}", path.display()))?)
        .context("invalid model metadata")
}

fn checked_weights(path: &Path, spec: ModelSpec) -> Result<TensorMap> {
    let map = tnsr_io::decode(fs::read(path.join("model.safetensors"))?)?;
    let roles = spec.bindings()?;
    ensure!(map.len() == roles.len(), "unexpected number of HF tensors");
    for role in roles {
        let view = map
            .get(&role.hf)
            .with_context(|| format!("missing {}", role.hf))?;
        ensure!(
            view.shape() == role.shape && view.dtype() != tnsr_io::Dtype::U32,
            "invalid shape or dtype for {}",
            role.hf
        );
    }
    Ok(map)
}

fn prepare(spec: ModelSpec, map: TensorMap) -> Result<Decoder> {
    let c = spec.config;
    let mut parts: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    for role in spec.bindings()? {
        let (shape, rows) = parts.entry(role.target).or_insert_with(|| {
            let mut s = role.shape.clone();
            s[0] = 0;
            (s, Vec::new())
        });
        shape[0] += role.shape[0];
        let values = map[&role.hf].promote_f32()?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite {}",
            role.hf
        );
        rows.extend(values);
    }
    drop(map);
    let output = parts.remove("output.weight").map(|(_, v)| v);
    let mut biases = Vec::new();
    if spec.qkv_bias {
        for i in 0..c.layers {
            biases.push(
                parts
                    .remove(&format!("layer.{i}.qkv.bias"))
                    .context("missing QKV bias")?
                    .1,
            );
        }
    }
    let mut params = NamedParameters::default();
    for (key, (shape, data)) in parts {
        params.insert(key, data, shape, "inference".into())?;
    }
    Decoder::from_projections(
        c,
        &params,
        spec.kv_heads,
        &vec![None; c.layers],
        output.as_deref(),
        spec.qkv_bias.then_some(&biases),
    )
}

fn sha(bytes: &[u8]) -> String {
    ring::digest::digest(&ring::digest::SHA256, bytes)
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn check_tokenizer(tok: &Tokenizer, spec: ModelSpec, eos: u32) -> Result<()> {
    let len = tok.get_vocab_size(true);
    let padded = spec.qkv_bias
        && spec.config.vocab == 152064
        && len == 151665
        && tok.token_to_id("<|im_start|>") == Some(151644)
        && eos == 151645;
    ensure!(
        (len == spec.config.vocab || padded)
            && tok.get_truncation().is_none()
            && tok.get_padding().is_none()
            && tok.id_to_token(eos).is_some(),
        "tokenizer vocabulary or truncation mismatch"
    );
    Ok(())
}

/// Immutable host model. CPU sessions share weights. Each CUDA session
/// owns its upload and all sessions start with empty KV.
pub struct Model {
    decoder: Decoder,
    #[cfg(feature = "cuda")]
    packed: Option<(ModelSpec, BTreeMap<String, tnsr_io::gguf::GgufTensor>)>,
    tokenizer: Tokenizer,
    eos: u32,
    template: String,
    revision: String,
}

impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        if path.is_file() {
            return gguf::load(path);
        }
        let config = json(&path.join("config.json"))?;
        let (spec, eos) = parse_config(&config)?;
        let tok = fs::read(path.join("tokenizer.json"))?;
        let tokenizer = Tokenizer::from_bytes(&tok).map_err(|e| anyhow::anyhow!("{e}"))?;
        check_tokenizer(&tokenizer, spec, eos)?;
        let meta = json(&path.join("tokenizer_config.json"))?;
        let template = meta["chat_template"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        ensure!(
            tokenizer.token_to_id(meta["eos_token"].as_str().context("missing EOS")?) == Some(eos),
            "EOS mismatch"
        );
        let map = checked_weights(path, spec)?;
        let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
        digest.update(&serde_json::to_vec(&config)?);
        digest.update(&tok);
        digest.update(template.as_bytes());
        for (key, t) in &map {
            digest.update(key.as_bytes());
            digest.update(t.dtype().to_string().as_bytes());
            digest.update(t.data());
        }
        Ok(Self {
            decoder: prepare(spec, map)?,
            #[cfg(feature = "cuda")]
            packed: None,
            tokenizer,
            eos,
            template,
            revision: sha(digest.finish().as_ref()),
        })
    }
    pub fn revision(&self) -> &str {
        &self.revision
    }
    pub fn session(&self) -> Decoder {
        self.decoder.fork()
    }
    pub fn eos(&self) -> u32 {
        self.eos
    }
    pub fn supports_tools(&self) -> bool {
        self.eos == 151645 && qwen::qualified(&self.template)
    }
    pub fn render_tools(&self, messages: &[Value], tools: &[Value]) -> Result<String> {
        ensure!(
            self.supports_tools(),
            "model lacks a qualified tool template"
        );
        qwen::render_tools(&qwen::tool_template(&self.template)?, messages, tools)
    }
    pub fn vocabulary(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }
    pub fn render(&self, messages: &[(String, String)]) -> Result<String> {
        if self.eos == 151645 {
            return qwen::render(&self.template, messages);
        }
        ensure!(
            sha(self.template.as_bytes())
                == "872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788"
                && self.tokenizer.token_to_id("<|im_start|>") == Some(1)
                && self.eos == 2,
            "unqualified prompt template"
        );
        let mut out = String::new();
        if messages.first().context("empty chat")?.0 != "system" {
            out.push_str("<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n");
        }
        for (role, text) in messages {
            ensure!(
                matches!(role.as_str(), "system" | "assistant" | "user"),
                "unsupported role"
            );
            ensure!(
                !text.contains("<|im_start|>") && !text.contains("<|im_end|>"),
                "reserved chat delimiter"
            );
            out.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"));
        }
        out.push_str("<|im_start|>assistant\n");
        Ok(out)
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        ensure!(
            ids.iter()
                .all(|&id| self.tokenizer.id_to_token(id).is_some()),
            "invalid or padded token ID"
        );
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}
