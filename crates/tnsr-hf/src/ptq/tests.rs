use super::*;
use tnsr_io::Snapshot;
use tnsr_lm::Attention;
use tnsr_nn::LayerLoop;

const TOK: &[u8] = include_bytes!("../../tests/fixtures/tokenizer.json");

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
            ..Default::default()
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
        format: None,
        embedding_format: None,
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
        (WeightFormat::F32, 0.),
        (WeightFormat::Q8_0, 0.1),
        (WeightFormat::Q4_0, 1.5),
    ] {
        args.format = Some(format);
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
        if format == WeightFormat::F32 {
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

#[test]
fn mixed_export_tracks_effective_bytes_and_rejects_inconsistent_metadata() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut args = fixture(temp.path())?;
    args.format = Some(WeightFormat::Q4_0);
    args.embedding_format = Some(WeightFormat::Q8_0);
    let result = quantize(&args)?;
    let info = super::super::inspect(&args.to)?;
    assert_eq!(
        result["policy"],
        json!({"matrices":"q4_0", "embedding":"q8_0"})
    );
    assert_eq!(result["policy"], info["policy"]);
    let weights = &result["weights"];
    assert_eq!(weights["fp32_fallback_bytes"], 2 * 32 * 48 * 4);
    assert_eq!(
        weights["fallback_bytes_by_format"],
        json!({"q4_0": 2 * 32 * 48 * 4})
    );
    let formats = &weights["by_format"];
    assert_eq!(formats["q8_0"]["payload_bytes"], 269 * 34);
    assert_eq!(
        formats["q8_0"]["rmse"],
        weights["per_matrix"]["token.weight"]["rmse"]
    );
    assert_eq!(formats["q4_0"]["tensors"], 8);
    assert_eq!(formats["f32"]["tensors"], 7);
    assert_eq!(formats["f32"]["rmse"], 0.);
    let bytes: u64 = ["q4_0", "q8_0", "f32"]
        .iter()
        .map(|key| formats[key]["payload_bytes"].as_u64().unwrap())
        .sum();
    assert_eq!(weights["payload_bytes"], bytes);
    let file = Gguf::open(&args.to)?;
    assert_eq!(file.metadata["tnsr.version"], 2);
    assert_eq!(file.metadata["tnsr.embedding_format"], "q8_0");
    assert_eq!(file.tensors["token.weight"].encoding(), Encoding::Q8_0);
    assert_eq!(
        file.tensors["layer.0.qkv.weight"].encoding(),
        Encoding::Q4_0
    );
    for kind in [None, Some("f32"), Some("unknown")] {
        let mut bad = Gguf::open(&args.to)?;
        bad.metadata.remove("tnsr.embedding_format");
        if let Some(kind) = kind {
            bad.metadata
                .insert("tnsr.embedding_format".into(), kind.into());
        }
        assert!(load(bad, String::new()).is_err());
    }
    let mut bad = file;
    bad.metadata.insert("tnsr.version".into(), 1.into());
    assert!(load(bad, String::new()).is_err());
    Ok(())
}

#[test]
fn qat_inherits_checkpoint_policy_unless_overridden() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut args = fixture(temp.path())?;
    let mut bundle = Bundle::open(&args.source)?;
    bundle.application = "rust-qat".into();
    let policy = json!({"matrices":"q4_0", "embedding":"f32"});
    bundle.state = Some(json!({
        "tokenizer_sha256":sha(TOK), "step":2,
        "qat":{"policy":policy, "start_step":5}
    }));
    args.source = temp.path().join("qat");
    bundle.publish(&args.source)?;
    let result = quantize(&args)?;
    assert_eq!(result["policy"], policy);
    assert_eq!(result["weights"]["packed_matrices"], 8);
    assert_eq!(result["weights"]["fp32_fallback_bytes"], 2 * 32 * 48 * 4);
    assert_eq!(
        Gguf::open(&args.to)?.tensors["token.weight"].encoding(),
        Encoding::F32
    );

    args.embedding_format = Some(WeightFormat::Q8_0);
    args.to = temp.path().join("embedding.gguf");
    let result = quantize(&args)?;
    assert_eq!(result["format"], "q4_0");
    assert_eq!(result["embedding_format"], "q8_0");

    args.embedding_format = None;
    args.format = Some(WeightFormat::Q8_0);
    args.to = temp.path().join("uniform.gguf");
    let result = quantize(&args)?;
    assert_eq!(
        result["policy"],
        json!({"embedding":"q8_0", "matrices":"q8_0"})
    );
    let mut uniform = Gguf::open(&args.to)?;
    assert_eq!(uniform.metadata["tnsr.version"], 1);
    assert!(!uniform.metadata.contains_key("tnsr.embedding_format"));
    uniform.metadata.insert("tnsr.version".into(), 2.into());
    uniform
        .metadata
        .insert("tnsr.embedding_format".into(), "q8_0".into());
    assert!(load(uniform, String::new()).is_err());

    args.source = temp.path().join("bad");
    args.to = temp.path().join("bad.gguf");
    bundle.state = Some(json!({"tokenizer_sha256":sha(TOK),"qat":{"policy":policy}}));
    bundle.publish(&args.source)?;
    assert!(quantize(&args).is_err());
    assert!(!args.to.exists());
    Ok(())
}

#[test]
fn train_export_and_score_share_one_rounding_policy() -> Result<()> {
    train_export_and_score(false)?;
    train_export_and_score(true)
}

fn train_export_and_score(packed_moments: bool) -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut export = fixture(root)?;
    let train = root.join("training.json");
    let held_out = root.join("eval.json");
    fs::write(&train, "[[1,2,3,4],[3,2,4,1]]")?;
    fs::write(&held_out, "[[102,110,268,0,9,8],[23,5,3]]")?;
    let args = crate::qat::Args {
        packed_moments,
        init_from: Some(export.source.clone()),
        resume: None,
        data: train,
        output: root.join("qat"),
        steps: 2,
        lr: None,
        precision: None,
        start_step: Some(1),
        matrices: Some(WeightFormat::Q4_0),
        embedding: Some(WeightFormat::Q8_0),
    };
    let metrics = crate::qat::run(&args)?;
    export.source = args.output.clone();
    let report = quantize(&export)?;
    assert_eq!(report["source"], metrics["identity"]);
    assert_eq!(report["policy"], metrics["qat"]["policy"]);
    let mut scoring = Score {
        model: export.to,
        data: held_out,
        check_against: Some(args.output),
        max_logit_error: Some(0.0001),
    };
    let result = score(&scoring)?;
    assert_eq!(result["targets"], 7);
    let rows = result["row_loss_nats"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    let weighted = (rows[0].as_f64().unwrap() * 5. + rows[1].as_f64().unwrap() * 2.) / 7.;
    assert!((result["loss_nats"].as_f64().unwrap() - weighted).abs() < 1e-12);
    assert_eq!(result["revision"], report["sha256"]);
    assert_eq!(result["policy"], report["policy"]);
    assert!(result["perplexity"].as_f64().unwrap() > 1.);
    scoring.check_against = args.init_from;
    assert!(score(&scoring).is_err());
    scoring.check_against = None;
    scoring.max_logit_error = None;
    assert_eq!(score(&scoring)?["loss_nats"], result["loss_nats"]);
    for bad in ["[]", "[[1]]", "[[1,269]]"] {
        fs::write(&scoring.data, bad)?;
        assert!(score(&scoring).is_err());
    }
    Ok(())
}

#[test]
fn unsupported_attention_is_rejected_before_export() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let mut args = fixture(root)?;
    let mut bundle = Bundle::open(&args.source)?;
    bundle.optimizer = None;
    let mut cfg: ModelConfig = serde_json::from_value(bundle.config.clone())?;
    cfg.base.layer_loop = None;
    for (mla_rank, head_dim, expected) in [(Some(8), None, "MLA"), (None, Some(4), "full-width")] {
        cfg.attention = Attention {
            mla_rank,
            ..Default::default()
        };
        cfg.base.head_dim = head_dim;
        let model = tnsr_lm::Decoder::new(cfg, 42)?;
        bundle.config = serde_json::to_value(cfg)?;
        bundle.model = Snapshot::capture(model.parameters())?;
        args.source = root.join(expected);
        bundle.publish(&args.source)?;
        let dest = root.join("hf");
        let err = export_hf(&args.source, root, &dest).unwrap_err();
        assert!(err.to_string().contains(expected), "{err}");
        assert!(!dest.exists());
        if mla_rank.is_some() {
            assert_eq!(config(&serde_json::to_vec(&cfg)?)?.attention, cfg.attention);
            let err = quantize(&args).unwrap_err();
            assert!(err.to_string().contains("MLA"), "{err}");
            assert!(!args.to.exists());
        }
    }
    Ok(())
}
