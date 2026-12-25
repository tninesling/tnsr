use super::*;
use clap::Parser;
use std::path::Path;
use tnsr_core::quantization::fake_quantize;
use tnsr_io::{Bundle, Snapshot};

fn fixture(root: &Path, application: &str) -> Result<Args> {
    fixture_with_width(root, application, 32)
}

fn fixture_with_width(root: &Path, application: &str, width: usize) -> Result<Args> {
    let model = tnsr_lm::Decoder::new(
        tnsr_nn::RotaryDecoderConfig {
            vocab: 32,
            width,
            hidden: 48, // Unaligned down projection must stay dense.
            heads: 4,
            max_sequence: 4,
            layers: 1,
            ..tnsr_nn::RotaryDecoderConfig::RUST_126M
        },
        123,
    )?;
    let source = root.join("source");
    let data = root.join("rows.json");
    fs::write(&data, "[[1,2,3,4],[5,6,7,8],[9,9,2,1]]")?;
    let weights = Snapshot::capture(model.parameters())?;
    Bundle {
        application: application.into(),
        config: serde_json::to_value(model.config())?,
        // Fine-tuning starts fresh even when the parent has training state.
        optimizer: (application == "rust-grpo").then(|| weights.clone()),
        model: weights,
        state: Some(json!({"tokenizer_sha256":crate::sha(b"test vocabulary"),"step":26})),
    }
    .publish(&source)?;
    Ok(Args {
        packed_moments: false,
        init_from: Some(source),
        resume: None,
        data,
        output: root.join("full"),
        steps: 4,
        lr: Some(0.001),
        precision: None,
        start_step: Some(2),
        matrices: None,
        embedding: None,
    })
}

#[test]
fn restart_across_rounding_boundary_matches_every_update() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut args = fixture(root, "rust-grpo")?;
    let source = root.join("source");
    let (original, identity) = Bundle::open_with_identity(&source)?;
    let full = run(&args)?;
    let metrics = full["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 4);
    for (i, m) in metrics.iter().enumerate() {
        assert_eq!(m["step"], i + 1);
        assert_eq!(m["row"], i % 3);
        assert!(m["loss"].as_f64().unwrap().is_finite());
        assert!(m["gradient_norm"].as_f64().unwrap() > 0.);
        assert_eq!(m["policy"]["matrices"], if i < 2 { "f32" } else { "q4_0" });
        assert_eq!(m["policy"]["embedding"], if i < 2 { "f32" } else { "q8_0" });
    }
    let final_bundle = Bundle::resume(&args.output, "rust-qat")?;
    let saved = final_bundle.state.unwrap();
    assert_eq!(saved["step"], 4);
    assert_eq!(saved["source"], serde_json::to_value(&identity)?);
    assert_eq!(saved["tokenizer_sha256"], crate::sha(b"test vocabulary"));
    let weights = final_bundle.model.tensors["token.weight"].to_f32()?;
    assert_ne!(weights, original.model.tensors["token.weight"].to_f32()?);
    assert_ne!(weights, fake_quantize(&weights, 32, WeightFormat::Q8_0)?);

    args.output = root.join("one");
    args.steps = 1;
    assert_eq!(run(&args)?["metrics"][0], metrics[0]);
    // Leave flags unspecified to exercise inheritance of non-default values.
    args.init_from = None;
    args.resume = Some(args.output.clone());
    args.lr = None;
    args.start_step = None;
    args.output = root.join("three");
    args.steps = 2;
    let next = run(&args)?;
    assert_eq!(next["metrics"], json!(metrics[1..3]));
    args.resume = Some(args.output.clone());
    args.output = root.join("four");
    args.steps = 1;
    let last = run(&args)?;
    assert_eq!(last["metrics"][0], metrics[3]);
    assert_eq!(last["identity"], full["identity"]);
    for file in fs::read_dir(root.join("full"))? {
        let file = file?;
        assert_eq!(
            fs::read(file.path())?,
            fs::read(args.output.join(file.file_name()))?
        );
    }
    assert_eq!(Bundle::open_with_identity(&source)?.1, identity);

    // The delayed updates must match a dense control until the threshold.
    args.init_from = Some(source);
    args.resume = None;
    args.output = root.join("dense");
    args.lr = Some(0.001);
    args.steps = 3;
    args.matrices = Some(WeightFormat::F32);
    args.embedding = Some(WeightFormat::F32);
    let dense = run(&args)?;
    assert_eq!(dense["metrics"][0], metrics[0]);
    assert_eq!(dense["metrics"][1], metrics[1]);
    assert_ne!(dense["metrics"][2]["loss"], metrics[2]["loss"]);
    Ok(())
}

#[test]
fn rejects_changed_settings_data_and_corrupt_resume() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut args = fixture(root, "rust-lm")?;
    args.steps = 1;
    run(&args)?;
    assert!(run(&args).is_err()); // Existing generations are immutable.
    let checkpoint = args.output.clone();
    args.resume = Some(checkpoint.clone());
    args.init_from = None;
    args.output = root.join("rejected");
    for change in [
        Args {
            packed_moments: true,
            ..args.clone()
        },
        Args {
            precision: Some(Precision::Bf16),
            ..args.clone()
        },
        Args {
            lr: Some(0.002),
            ..args.clone()
        },
        Args {
            start_step: Some(1),
            ..args.clone()
        },
        Args {
            matrices: Some(WeightFormat::Q8_0),
            ..args.clone()
        },
        Args {
            embedding: Some(WeightFormat::F32),
            ..args.clone()
        },
        Args {
            resume: Some(root.join("source")),
            ..args.clone()
        },
        Args {
            output: checkpoint.join("nested/checkpoint"),
            ..args.clone()
        },
    ] {
        assert!(run(&change).is_err());
    }
    let data = fs::read(&args.data)?;
    fs::write(&args.data, "[[4,3,2,1]]")?;
    assert!(run(&args).is_err());
    fs::write(&args.data, data)?;

    let mut invalid = Bundle::open(&checkpoint)?;
    let archive = invalid.optimizer.as_mut().unwrap();
    archive
        .layout
        .groups
        .insert("first.token.weight".into(), "other".into());
    invalid.publish(&root.join("invalid"))?;
    assert!(
        run(&Args {
            resume: Some(root.join("invalid")),
            ..args.clone()
        })
        .is_err()
    );
    let optimizer = checkpoint.join("optimizer.safetensors");
    let mut bytes = fs::read(&optimizer)?;
    bytes[0] ^= 1;
    fs::write(optimizer, bytes)?;
    assert!(run(&args).unwrap_err().to_string().contains("checksum"));
    assert!(!args.output.exists());
    Ok(())
}

#[test]
fn validates_all_rows_and_exclusive_cli_modes() -> Result<()> {
    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }
    let base = ["qat", "--data", "rows", "--output", "out"];
    assert!(Cli::try_parse_from(base).is_err());
    assert!(
        Cli::try_parse_from(
            base.into_iter()
                .chain(["--resume", "a", "--init-from", "b"])
        )
        .is_err()
    );
    let cli =
        Cli::try_parse_from(
            base.into_iter()
                .chain(["--init-from", "x", "--matrices", "q8_0"]),
        )?;
    assert_eq!(cli.args.matrices, Some(WeightFormat::Q8_0));

    let tmp = tempfile::tempdir()?;
    let mut args = fixture(tmp.path(), "rust-lm")?;
    args.steps = 1;
    for rows in [
        "[]",
        "[[1]]",
        "[[1,2],[3]]",
        "[[1,2],[3,32]]",
        "[[1,2,3,4,5,6]]",
    ] {
        fs::write(&args.data, rows)?;
        assert!(run(&args).is_err());
        assert!(!args.output.exists());
    }
    Ok(())
}

#[test]
fn bf16_compute_rounding_is_independent_of_weight_policy_and_resumes() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut args = fixture(tmp.path(), "rust-lm")?;
    args.steps = 2;
    args.start_step = Some(0);
    args.precision = Some(Precision::Bf16);
    let full = run(&args)?;
    assert_eq!(full["settings"]["precision"], "bf16");
    assert_eq!(full["metrics"][0]["policy"]["matrices"], "q4_0");
    args.output = tmp.path().join("split");
    args.steps = 1;
    let first = run(&args)?;
    args.output = tmp.path().join("fp32");
    args.precision = Some(Precision::F32);
    let dense_compute = run(&args)?;
    assert_ne!(
        first["identity"]["model_sha256"],
        dense_compute["identity"]["model_sha256"]
    );
    args.init_from = None;
    args.resume = Some(tmp.path().join("split"));
    args.output = tmp.path().join("resumed");
    assert!(run(&args).is_err());
    args.precision = None;
    let resumed = run(&args)?;
    assert_eq!(resumed["identity"], full["identity"]);
    assert_eq!(resumed["metrics"][0], full["metrics"][1]);
    Ok(())
}

#[test]
fn rejects_silent_fallback_to_fully_dense_training() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut args = fixture_with_width(tmp.path(), "rust-lm", 16)?;
    assert!(
        run(&args)
            .unwrap_err()
            .to_string()
            .contains("no matrices eligible")
    );
    assert!(!args.output.exists());
    args.matrices = Some(WeightFormat::F32);
    args.embedding = Some(WeightFormat::F32);
    run(&args)?;
    Ok(())
}

#[test]
fn packed_bf16_restart_preserves_every_byte_and_rejects_invalid_codes() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut args = fixture(root, "rust-lm")?;
    args.precision = Some(Precision::Bf16);
    args.packed_moments = true;
    let full = run(&args)?;
    args.steps = 1;
    args.output = root.join("one");
    assert_eq!(run(&args)?["metrics"][0], full["metrics"][0]);
    // The first update uses full precision moments before the first packing.
    let dense = Args {
        packed_moments: false,
        output: root.join("dense"),
        ..args.clone()
    };
    run(&dense)?;
    assert_eq!(
        fs::read(args.output.join("model.safetensors"))?,
        fs::read(dense.output.join("model.safetensors"))?
    );
    let bytes = |dir: &Path| fs::metadata(dir.join("optimizer.safetensors")).map(|m| m.len());
    assert!(bytes(&args.output)? < bytes(&dense.output)?);
    let mut bundle = Bundle::resume(&args.output, "rust-qat")?;
    let archive = bundle.optimizer.as_mut().unwrap();
    let key = "first.words.token.weight";
    let words = &archive.tensors[key];
    assert_eq!(words.dtype(), tnsr_io::Dtype::U32);
    assert_eq!(
        archive.tensors["second.scales.token.weight"].dtype(),
        tnsr_io::Dtype::F32
    );
    let mut codes = words.to_u32()?;
    codes[0] = (codes[0] & !255) | 128;
    archive.tensors.insert(
        key.into(),
        tnsr_io::TensorView::from_u32(words.shape().to_vec(), &codes)?,
    );
    bundle.publish(&root.join("corrupt"))?;
    args.init_from = None;
    args.resume = Some(args.output.clone());
    args.packed_moments = false;
    args.precision = None;
    args.output = root.join("resumed");
    args.steps = 3;
    assert!(
        run(&Args {
            resume: Some(root.join("corrupt")),
            ..args.clone()
        })
        .is_err()
    );
    let resumed = run(&args)?;
    assert_eq!(
        resumed["metrics"],
        json!(full["metrics"].as_array().unwrap()[1..])
    );
    assert_eq!(resumed["identity"], full["identity"]);
    for file in fs::read_dir(root.join("full"))? {
        let file = file?;
        assert_eq!(
            fs::read(file.path())?,
            fs::read(args.output.join(file.file_name()))?
        );
    }
    Ok(())
}
