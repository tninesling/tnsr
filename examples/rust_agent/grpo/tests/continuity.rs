use super::*;
use std::path::Path;

fn fixture(root: &Path, cuda: bool) -> Result<Options> {
    let checkpoint = root.join("sft");
    let tokenizer = root.join("tokenizer.json");
    let groups = root.join("groups.jsonl");
    let (width, heads, vocab, sequence) = if cuda {
        (128, 2, 512, 64)
    } else {
        (8, 1, 269, 8)
    };
    let model = RotaryDecoder::new(
        RotaryDecoderConfig {
            vocab,
            layers: 1,
            width,
            heads,
            hidden: 2 * width,
            max_sequence: sequence,
            ..RotaryDecoderConfig::RUST_126M
        },
        42,
    )?;
    model.parameters().save(
        checkpoint.join("model"),
        serde_json::to_value(model.config())?,
    )?;
    let mut codec: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../integrations/rust_agent/fixtures/tokenizer.json"
    ))?;
    codec["vocab_size"] = json!(vocab);
    codec["merges"] = json!((0..vocab - 268).map(|i| [i, 0]).collect::<Vec<_>>());
    fs::write(&tokenizer, serde_json::to_vec(&codec)?)?;
    fs::write(
        checkpoint.join("state.json"),
        serde_json::to_vec(&json!({
            "version":1,"tokenizer_sha256":dataset::sha256(&tokenizer)?,
            "dataset_sha256":"fixture","split_sha256":dataset::split_hash(),
            "sequence":sequence,"seed":42,"step":123,"valid_tokens":123,"padded_positions":456,
            "next_row":123,"rows_per_update":1,"schedule":{"name":"cosine"},"optimizer":{"name":"AdamW"}
        }))?,
    )?;
    let before = logs(&model)?;
    let mut group = pair();
    for (i, action) in [98, 99].into_iter().enumerate() {
        group["candidates"][i]["response_ids"] = json!([action]);
        group["candidates"][i]["old_logprobs"] = json!([before[action]]);
        group["candidates"][i]["ref_logprobs"] = json!([before[action]]);
    }
    fs::write(&groups, format!("{group}\n"))?;
    Ok(Options {
        checkpoint,
        tokenizer,
        groups,
        output: root.join("first"),
        persistent: true,
        lr: 1e-5,
        clip: 0.2,
        beta: 0.01,
        epochs: 1,
        #[cfg(feature = "cuda")]
        cuda,
    })
}

fn continuity(cuda: bool) -> Result<()> {
    let root = PathBuf::from("target").join(format!("grpo-adam-{}", rand::random::<u64>()));
    let args = fixture(&root, cuda)?;
    let opts = |from: &str, to: &str| Options {
        checkpoint: root.join(from),
        output: root.join(to),
        groups: root.join("groups.jsonl"),
        tokenizer: root.join("tokenizer.json"),
        ..args
    };
    // Replay the same synthetic batch twice to isolate serialization from sampling.
    run(Options {
        epochs: 2,
        ..opts("sft", "continuous")
    })?;
    run(opts("sft", "first"))?;
    run(opts("first", "resumed"))?;
    let (st, _) = load(&root.join("resumed"))?;
    assert_eq!((st.step, st.next_row, st.valid_tokens), (2, 4, 4));
    assert_eq!(st.optimizer["model_only"], false);
    for dir in ["model", "optimizer"] {
        let (reference, _) = NamedParameters::load(root.join("continuous").join(dir))?;
        let (resumed, _) = NamedParameters::load(root.join("resumed").join(dir))?;
        let mut max_error = 0_f32;
        let mut max_value = 0_f32;
        for (name, entry) in reference.iter() {
            let other = resumed.get(name, entry.parameter.shape())?;
            for (x, y) in entry.parameter.values()?.iter().zip(other.values()?) {
                max_value = max_value.max(x.abs());
                max_error = max_error.max((x - y).abs());
            }
        }
        assert!(max_value > 0.);
        let tolerance = if cuda { 1e-6 + 1e-3 * max_value } else { 1e-7 };
        assert!(
            max_error <= tolerance,
            "{dir} max delta {max_error} exceeds {tolerance}"
        );
    }
    if !cuda {
        // Fresh rollout with a different group size. Cumulative counts
        // cannot be reconstructed from current batch size times step.
        let (first, model) = load(&root.join("first"))?;
        assert_eq!(
            (
                first.step,
                first.next_row,
                first.valid_tokens,
                first.padded_positions
            ),
            (1, 2, 2, 0)
        );
        let current = logs(&model)?;
        let mut group: serde_json::Value = serde_json::from_slice(&fs::read(&args.groups)?)?;
        for (i, action) in [98, 99].into_iter().enumerate() {
            group["candidates"][i]["old_logprobs"] = json!([current[action]]);
        }
        let extra = group["candidates"][1].clone();
        group["candidates"].as_array_mut().unwrap().push(extra);
        fs::write(&args.groups, format!("{group}\n"))?;
        run(opts("first", "new-batch"))?;
        let (st, _) = load(&root.join("new-batch"))?;
        assert_eq!(
            (st.step, st.next_row, st.valid_tokens, st.rows_per_update),
            (2, 5, 5, 3)
        );
        let bad = || opts("first", "reject");
        assert!(run(Options { lr: 1e-4, ..bad() }).is_err());
        assert!(run(Options { beta: 0., ..bad() }).is_err());
        assert!(run(Options { clip: 0.4, ..bad() }).is_err());
        run(Options {
            persistent: false,
            ..opts("sft", "legacy")
        })?;
        assert!(run(opts("legacy", "reject")).is_err());
        let file = root.join("first/optimizer/weights.f32");
        let mut bytes = fs::read(&file)?;
        bytes[0] ^= 1;
        fs::write(file, bytes)?;
        assert!(run(bad()).unwrap_err().to_string().contains("checksum"));
        assert!(!root.join("reject").exists());
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn persistent_cpu_matches_two_uninterrupted_steps() -> Result<()> {
    continuity(false)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a free CUDA device"]
fn persistent_cuda_matches_two_uninterrupted_steps() -> Result<()> {
    continuity(true)
}
