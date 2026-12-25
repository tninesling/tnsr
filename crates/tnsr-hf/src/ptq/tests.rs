use super::*;
use tnsr_io::Snapshot;
use tnsr_lm::Attention;
use tnsr_nn::LayerLoop;

const TOK: &[u8] = include_bytes!("../../../../integrations/rust_agent/fixtures/tokenizer.json");

fn fixture(root: &Path) -> Result<Quantize> {
    let config = ModelConfig {
        base: RotaryDecoderConfig {
            vocab: 269,
            layers: 2,
            width: 32,
            hidden: 48, // Down projection has no complete block per row.
            heads: 4,
            max_sequence: 32,
            layer_loop: Some(LayerLoop {
                start: 0,
                end: 1,
                repeats: 2,
            }),
            ..RotaryDecoderConfig::RUST_126M
        },
        attention: Attention {
            window: Some(3),
            global_every: Some(2),
            kv_heads: Some(2),
        },
    };
    let model = tnsr_lm::Decoder::new(config, 42)?;
    let params = Snapshot::capture(model.parameters())?;
    let bundle = Bundle {
        application: "rust-grpo".into(),
        model: params.clone(),
        config: serde_json::to_value(config)?,
        optimizer: Some(params),
        state: Some(json!({"tokenizer_sha256":sha(TOK),"step":42})),
    };
    let source = root.join("training");
    bundle.publish(&source)?;
    let tokenizer = root.join("tokenizer.json");
    fs::write(&tokenizer, TOK)?;
    Ok(Quantize {
        source,
        tokenizer,
        to: root.join("model.gguf"),
        format: Quantization::Q8_0,
        max_rmse: None,
    })
}

#[test]
fn standalone_quantization_preserves_native_execution() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut args = fixture(temp.path())?;
    let (source, identity) = Bundle::open_with_identity(&args.source)?;
    let config: ModelConfig = serde_json::from_value(source.config)?;
    let mut dense = Decoder::from_grouped_parameters(
        config.base,
        &source.model.load_weights()?,
        config.kv_heads(),
        &config.windows()?,
    )?;
    let ids = [102, 110, 11, 0, 268, 7, 8, 9];
    let expected = dense.prefill(&ids)?;
    for (format, tolerance) in [
        (Quantization::F32, 0.),
        (Quantization::Q8_0, 0.1),
        (Quantization::Q4_0, 1.5),
    ] {
        args.format = format;
        args.to = temp.path().join(format!("{format:?}.gguf"));
        let report = quantize(&args)?;
        assert_eq!(report["source"], serde_json::to_value(&identity)?);
        assert!(quantize(&args).is_err());
        let info = super::super::inspect(&args.to)?;
        assert_eq!(info["logical_layers"], 3);
        assert_eq!(info["training_state"], false);
        assert_eq!(info["cpu_kv_bytes_at_capacity"], 2 * (3 + 32 + 3) * 16 * 4);
        let model = Model::load(&args.to)?;
        assert_eq!(model.revision(), report["sha256"]);
        assert_eq!(model.encode("fn")?, [268]);
        let scores = model.session().prefill(&ids)?;
        if format == Quantization::F32 {
            assert_eq!(scores, expected);
        } else {
            assert_eq!(report["weights"]["packed_matrices"], 9);
            assert_eq!(
                report["weights"]["fp32_fallback_matrices"],
                json!(["layer.0.down.weight", "layer.1.down.weight"])
            );
            assert!(
                scores
                    .iter()
                    .zip(&expected)
                    .all(|(x, y)| (x - y).abs() < tolerance)
            );
        }

        // Isolate runtime error from quantization error by building a dense
        // decoder from exactly the exported rows, with the native schedule.
        let file = Gguf::open(&args.to)?;
        let mut params = NamedParameters::default();
        for (key, tensor) in file.tensors {
            params.insert(
                key,
                tensor.to_f32()?,
                tensor.shape().to_vec(),
                "reference".into(),
            )?;
        }
        let mut reference = Decoder::from_grouped_parameters(
            config.base,
            &params,
            config.kv_heads(),
            &config.windows()?,
        )?;
        let mut session = model.session();
        assert_eq!(scores, reference.prefill(&ids)?);
        assert_eq!(session.prefill(&ids[..4])?, reference.prefill(&ids[..4])?);
        for &id in &ids[4..] {
            assert_eq!(session.append(&[id])?, reference.append(&[id])?);
        }
    }
    assert_eq!(Bundle::open_with_identity(&args.source)?.1, identity);
    Ok(())
}

#[test]
fn failed_export_never_publishes_or_changes_source() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut args = fixture(temp.path())?;
    let identity = Bundle::open_with_identity(&args.source)?.1;
    for limit in [0., -1., f64::NAN] {
        args.max_rmse = Some(limit);
        assert!(quantize(&args).is_err());
        assert!(!args.to.exists());
    }
    args.max_rmse = None;
    args.to = args.source.join("inference.gguf");
    assert!(quantize(&args).is_err());
    assert_eq!(Bundle::open_with_identity(&args.source)?.1, identity);
    args.to = temp.path().join("export.gguf");
    fs::write(&args.tokenizer, b"{}")?;
    assert!(quantize(&args).is_err());
    assert!(!args.to.exists());
    fs::write(&args.tokenizer, TOK)?;
    quantize(&args)?;
    fs::write(&args.tokenizer, b"{}")?;
    assert_eq!(Model::load(&args.to)?.eos(), 258);
    let mut corrupt = fs::read(&args.to)?;
    let header = Header::parse(&corrupt, corrupt.len())?;
    let start = header.tensors["token.weight"].range.start;
    corrupt[start..start + 2].copy_from_slice(&[0, 0x7c]);
    let err = load(Gguf::decode(corrupt)?, String::new())
        .err()
        .context("accepted nonfinite scale")?;
    assert!(err.to_string().contains("token.weight"));
    let mut file = Gguf::open(&args.to)?;
    file.metadata.insert("tnsr.format".into(), "q4_0".into());
    assert!(load(file, String::new()).is_err());
    let mut file = Gguf::open(&args.to)?;
    file.metadata.insert("tnsr.tokenizer".into(), "{}".into());
    assert!(load(file, String::new()).is_err());
    Ok(())
}
