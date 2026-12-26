use super::*;
use std::io::Write;
use tnsr_io::{Bundle, TensorView, gguf};

/// Export native tied, global, non-recurring rotary weights with an explicit
/// tokenizer. The native tokenizer digest is required when recorded.
pub fn export_hf(source: &Path, tokenizer: &Path, to: &Path) -> Result<()> {
    let native = Bundle::open(source)?;
    ensure!(
        matches!(native.application.as_str(), "rust-lm" | "rust-grpo"),
        "unsupported native model"
    );
    let config: tnsr_lm::ModelConfig = serde_json::from_value(native.config)?;
    config.parameter_count()?;
    ensure!(
        config.attention.mla_rank.is_none(),
        "Llama export does not support MLA projections"
    );
    ensure!(
        config.head_width() * config.heads == config.width,
        "Llama export requires full-width attention"
    );
    ensure!(
        config.attention.window.is_none()
            && config.attention.global_every.is_none()
            && native.model.layout.aliases.is_empty(),
        "unsupported attention or tying"
    );
    let spec = ModelSpec {
        config: config.base,
        kv_heads: config.kv_heads(),
        tied: true,
        qkv_bias: false,
    };
    let tok = fs::read(tokenizer.join("tokenizer.json"))?;
    if let Some(state) = native.state {
        ensure!(
            state["tokenizer_sha256"] == sha(&tok),
            "tokenizer checksum mismatch"
        );
    }
    let (tok, meta) = if tnsr_io::parse_json(&tok)?["version"] == 1 {
        native::convert(&tok)?
    } else {
        (tok, json(&tokenizer.join("tokenizer_config.json"))?)
    };
    let tokenizer = Tokenizer::from_bytes(&tok).map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(
        tokenizer.get_vocab_size(true) == config.vocab,
        "wrong tokenizer"
    );
    let eos = tokenizer
        .token_to_id(meta["eos_token"].as_str().context("missing EOS")?)
        .context("unknown EOS")?;
    let mut tensors = TensorMap::new();
    let mut offsets = BTreeMap::new();
    for role in spec.bindings()? {
        let view = native
            .model
            .tensors
            .get(&role.target)
            .context("missing native weight")?;
        let offset = offsets.entry(role.target).or_insert(0usize);
        let count: usize = role.shape.iter().product();
        let end = offset.checked_add(count).context("role overflow")?;
        let values = view.to_f32()?;
        ensure!(
            view.shape().get(1..) == Some(&role.shape[1..]),
            "bad native shape"
        );
        tensors.insert(
            role.hf,
            TensorView::from_f32(
                role.shape,
                values.get(*offset..end).context("invalid projection")?,
            )?,
        );
        *offset = end;
    }
    ensure!(
        native
            .model
            .tensors
            .iter()
            .all(|(k, v)| offsets.get(k) == Some(&(v.data().len() / 4))),
        "unexpected native weights"
    );
    let mut hf = serde_json::json!({"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_act":"silu","tie_word_embeddings":true,"hidden_size":config.width,"num_hidden_layers":config.layers,"intermediate_size":config.hidden,"num_attention_heads":config.heads,"num_key_value_heads":spec.kv_heads,"max_position_embeddings":config.max_sequence,"vocab_size":config.vocab,"rms_norm_eps":config.epsilon,"rope_theta":config.theta,"eos_token_id":eos});
    for key in ["bos_token", "pad_token"] {
        if let Some(token) = meta[key].as_str() {
            hf[format!("{key}_id")] = tokenizer
                .token_to_id(token)
                .context("missing special token")?
                .into();
        }
    }
    fs::create_dir(to)?;
    fs::write(to.join("model.safetensors"), tnsr_io::encode(&tensors)?)?;
    fs::write(to.join("tokenizer.json"), tok)?;
    fs::write(to.join("tokenizer_config.json"), serde_json::to_vec(&meta)?)?;
    fs::write(to.join("config.json"), serde_json::to_vec(&hf)?)?;
    checked_weights(to, parse_config(&hf)?.0)?;
    Ok(())
}

// Convert between half-split HF rotary rows and adjacent GGML pairs.
pub(super) fn row_index(index: usize, rows: usize, heads: usize) -> usize {
    let d = rows / heads;
    index / d * d + index % d % 2 * (d / 2) + index % d / 2
}

/// Dense or Q8_0 GGUF export. Use the original local tokenizer as sidecar.
pub fn export_gguf(source: &Path, to: &Path, q8: bool) -> Result<()> {
    export_gguf_with_format(
        source,
        to,
        if q8 {
            Quantization::Q8_0
        } else {
            Quantization::F32
        },
    )
}

/// Export a compatible Llama HF directory with an explicit weight-only policy.
pub fn export_gguf_with_format(source: &Path, to: &Path, format: Quantization) -> Result<()> {
    let (spec, eos) = parse_config(&json(&source.join("config.json"))?)?;
    ensure!(!spec.qkv_bias, "GGUF export supports Llama");
    let map = checked_weights(source, spec)?;
    let c = spec.config;
    let mut tensors = TensorMap::new();
    for role in spec.bindings()? {
        let mut values = map[&role.hf].promote_f32()?;
        if let Some(heads) = role.rotary_heads {
            let cols = values.len() / role.shape[0];
            let input = values.clone();
            for (r, row) in values.chunks_exact_mut(cols).enumerate() {
                let src = row_index(r, role.shape[0], heads) * cols;
                row.copy_from_slice(&input[src..src + cols]);
            }
        }
        tensors.insert(role.gguf, TensorView::from_f32(role.shape, &values)?);
    }
    let meta = json(&source.join("tokenizer_config.json"))?;
    let metadata = serde_json::from_value(serde_json::json!({
        "general.architecture":"llama","general.file_type":0,"llama.context_length":c.max_sequence,
        "llama.embedding_length":c.width,"llama.block_count":c.layers,"llama.feed_forward_length":c.hidden,
        "llama.attention.head_count":c.heads,"llama.attention.head_count_kv":spec.kv_heads,
        "llama.rope.freq_base":c.theta,"llama.attention.layer_norm_rms_epsilon":c.epsilon,
        "tokenizer.ggml.eos_token_id":eos,"tokenizer.chat_template":meta["chat_template"].as_str().unwrap_or_default(),"tnsr.tokenizer_sha256":sha(&fs::read(source.join("tokenizer.json"))?)
    }))?;
    let bytes = gguf::encode_quantized(&metadata, &tensors, format)?;
    let checked = gguf::Gguf::decode(bytes.clone())?;
    for (key, tensor) in &tensors {
        let actual = checked
            .tensors
            .get(key)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            actual.shape() == tensor.shape()
                && actual.encoding() == format.encoding(tensor.shape())
                && (actual.encoding() != gguf::Encoding::F32 || actual.data() == tensor.data()),
            "GGUF export mismatch for {key}"
        );
    }
    let mut file = fs::File::create_new(to)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(())
}

#[test]
fn native_hf_gguf_round_trip_and_tokenizer_integrity() -> Result<()> {
    let root = tempfile::tempdir()?;
    let tok = include_bytes!("../tests/fixtures/tokenizer.json");
    let tokenizer = root.path().join("tokenizer.json");
    fs::write(&tokenizer, tok)?;
    let config = RotaryDecoderConfig {
        vocab: 269,
        layers: 1,
        width: 32,
        hidden: 64,
        heads: 4,
        max_sequence: 16,
        ..RotaryDecoderConfig::RUST_126M
    };
    let model = tnsr_lm::Decoder::new(config, 42)?;
    let bundle = Bundle {
        application: "rust-lm".into(),
        model: tnsr_io::Snapshot::capture(model.parameters())?,
        config: serde_json::to_value(config)?,
        optimizer: None,
        state: Some(serde_json::json!({"tokenizer_sha256":sha(tok)})),
    };
    let source = root.path().join("native");
    let hf = root.path().join("hf");
    bundle.publish(&source)?;
    export_hf(&source, root.path(), &hf)?;
    assert!(export_hf(&source, root.path(), &hf).is_err());
    let loaded = Model::load(&hf)?;
    let ids = loaded.encode("fn 🦀")?;
    assert_eq!(loaded.decode(&ids)?, "fn 🦀");
    assert!(loaded.render(&[("user".into(), "text".into())]).is_err());
    let expected =
        Decoder::from_grouped_parameters(config, model.parameters(), config.heads, &[None])?
            .prefill(&ids)?;
    assert_eq!(loaded.session().prefill(&ids)?, expected);
    for q8 in [false, true] {
        let path = hf.join(format!("q8-{q8}.gguf"));
        export_gguf(&hf, &path, q8)?;
        assert!(export_gguf(&hf, &path, q8).is_err());
        let actual = Model::load(&path)?.session().prefill(&ids)?;
        if q8 {
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(x, y)| (x - y).abs() < 0.1)
            );
        } else {
            assert_eq!(actual, expected);
        }
    }
    let q4 = hf.join("q4.gguf");
    export_gguf_with_format(&hf, &q4, Quantization::Q4_0)?;
    let packed = gguf::Gguf::open(&q4)?;
    assert_eq!(
        packed.tensors["token_embd.weight"].encoding(),
        gguf::Encoding::Q4_0
    );
    let actual = Model::load(&q4)?.session().prefill(&ids)?;
    assert!(
        actual
            .iter()
            .zip(&expected)
            .all(|(x, y)| (x - y).abs() < 1.)
    );
    fs::write(&tokenizer, b"{}")?;
    assert!(export_hf(&source, root.path(), &root.path().join("changed")).is_err());
    fs::write(hf.join("tokenizer.json"), b"{}")?;
    assert!(Model::load(&hf.join("q8-true.gguf")).is_err());
    Ok(())
}
