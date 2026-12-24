use super::*;
use std::path::Path;
use tnsr_io::Bundle;

fn fixture(root: &Path, cuda: bool) -> Result<Options> {
    let checkpoint = root.join("sft");
    let tokenizer = root.join("tokenizer.json");
    let groups = root.join("groups.jsonl");
    let (width, heads, vocab, sequence) = if cuda {
        (128, 2, 512, 128)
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
        #[cfg(feature = "cuda")]
        worker: false,
    })
}

fn compare(expected: &Path, actual: &Path, cuda: bool) -> Result<()> {
    let reference = Bundle::resume(expected, "rust-grpo")?;
    let resumed = Bundle::resume(actual, "rust-grpo")?;
    assert_eq!(reference.config, resumed.config);
    for (dir, reference, resumed) in [
        ("model", reference.model, resumed.model),
        (
            "optimizer",
            reference.optimizer.unwrap(),
            resumed.optimizer.unwrap(),
        ),
    ] {
        assert_eq!(reference.layout, resumed.layout);
        let mut max_error = 0_f32;
        let mut max_value = 0_f32;
        for (name, entry) in reference.tensors {
            let other = &resumed.tensors[&name];
            assert_eq!(entry.shape(), other.shape());
            if !cuda {
                assert_eq!(entry.data(), other.data(), "{dir}/{name}");
            }
            for (x, y) in entry.to_f32()?.iter().zip(other.to_f32()?) {
                max_value = max_value.max(x.abs());
                max_error = max_error.max((x - y).abs());
            }
        }
        assert!(max_value > 0.);
        let tolerance = if cuda { 1e-6 + 1e-3 * max_value } else { 0. };
        assert!(
            max_error <= tolerance,
            "{dir} max delta {max_error} exceeds {tolerance}"
        );
    }
    Ok(())
}

fn save_legacy(source: &Path, dest: &Path) -> Result<()> {
    let bundle = Bundle::open(source)?;
    let state = bundle.state.unwrap();
    bundle
        .model
        .load_weights()?
        .save(dest.join("model"), bundle.config)?;
    fs::write(dest.join("state.json"), serde_json::to_vec(&state)?)?;
    if let Some(optimizer) = bundle.optimizer {
        optimizer
            .load_weights()?
            .save(dest.join("optimizer"), json!({"step": state["step"]}))?;
        fs::write(
            dest.join("grpo.json"),
            serde_json::to_vec(&persistent::checksums(dest)?)?,
        )?;
    }
    Ok(())
}

const COLD_ROOT: &str = "TNSR_TEST_GRPO_COLD_ROOT";

fn cold_metrics(root: &Path, source: &str) -> Result<(f64, f64)> {
    let result = std::process::Command::new(std::env::current_exe()?)
        .arg("grpo::tests::continuity::persistent_cpu_matches_two_uninterrupted_steps")
        .arg("--nocapture")
        .env(COLD_ROOT, root)
        .env("TNSR_TEST_GRPO_SOURCE", source)
        .output()?;
    assert!(result.status.success(), "{result:?}");
    let out = std::str::from_utf8(&result.stdout)?;
    let last = out
        .lines()
        .rev()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find(|value| value["epoch"].is_number())
        .context("missing GRPO metrics")?;
    Ok((
        last["loss"].as_f64().unwrap(),
        last["gradient_norm"].as_f64().unwrap(),
    ))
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
    run(opts("sft", "first"))?;
    run(opts("first", "resumed"))?;
    if cuda {
        run(Options {
            epochs: 2,
            ..opts("sft", "continuous")
        })?;
    } else {
        let old = root.join("legacy-parent");
        save_legacy(&root.join("first"), &old)?;
        let converted = root.join("converted");
        let id = import_grpo(&old)?.publish_with_identity(&converted)?;
        assert_eq!(id, persistent::verify(&root.join("first"))?);
        let reference = cold_metrics(&root, "sft")?;
        assert_eq!(cold_metrics(&root, "legacy-parent")?, reference);
        assert_eq!(cold_metrics(&root, "converted")?, reference);
        eprintln!(
            "GRPO CPU step 2 loss={} gradient_norm={}",
            reference.0, reference.1
        );
    }
    let (st, _) = load(&root.join("resumed"))?;
    assert_eq!((st.step, st.next_row, st.valid_tokens), (2, 4, 4));
    assert_eq!(st.optimizer["model_only"], false);
    compare(&root.join("continuous"), &root.join("resumed"), cuda)?;
    if !cuda {
        let old = root.join("legacy-parent");
        let converted = root.join("converted");
        compare(&root.join("continuous"), &root.join("old-restart"), false)?;
        assert_eq!(
            persistent::verify(&root.join("resumed"))?,
            persistent::verify(&root.join("cold"))?
        );
        let mut old_state = Bundle::open(&root.join("old-restart"))?.state.unwrap();
        let cold_state = Bundle::open(&root.join("cold"))?.state.unwrap();
        for (state, parent) in [
            (&old_state, old.join("model/weights.f32")),
            (&cold_state, converted.join("model.safetensors")),
        ] {
            assert_eq!(
                state["schedule"]["parent_weights_sha256"],
                dataset::sha256(&parent)?
            );
        }
        old_state["schedule"]["parent_weights_sha256"] =
            cold_state["schedule"]["parent_weights_sha256"].clone();
        assert_eq!(old_state, cold_state);
        fs::write(old.join("optimizer/weights.f32"), b"changed")?;
        assert!(import_grpo(&old).is_err());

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
        save_legacy(&root.join("legacy"), &root.join("old-weights"))?;
        let weights = import_grpo(&root.join("old-weights"))?;
        assert!(weights.optimizer.is_none());
        assert_eq!(weights.state, Bundle::open(&root.join("legacy"))?.state);
        let file = root.join("first/optimizer.safetensors");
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
    if let Some(root) = std::env::var_os(COLD_ROOT) {
        let root = PathBuf::from(root);
        let source = std::env::var("TNSR_TEST_GRPO_SOURCE")?;
        let (output, epochs) = match source.as_str() {
            "sft" => ("continuous", 2),
            "converted" => ("cold", 1),
            "legacy-parent" => ("old-restart", 1),
            _ => anyhow::bail!("unexpected test source"),
        };
        return run(Options {
            checkpoint: root.join(source),
            output: root.join(output),
            groups: root.join("groups.jsonl"),
            tokenizer: root.join("tokenizer.json"),
            persistent: true,
            lr: 1e-5,
            clip: 0.2,
            beta: 0.01,
            epochs,
            #[cfg(feature = "cuda")]
            cuda: false,
            #[cfg(feature = "cuda")]
            worker: false,
        });
    }
    continuity(false)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a free CUDA device"]
fn persistent_cuda_matches_two_uninterrupted_steps() -> Result<()> {
    continuity(true)
}

#[test]
fn session_rejects_another_valid_grpo_checkpoint() -> Result<()> {
    let root = PathBuf::from("target").join(format!("grpo-session-{}", rand::random::<u64>()));
    let mut args = fixture(&root, false)?;
    let mut session = Session::load(&args)?;
    session.update(&args, true)?;
    let alternate = root.join("other");
    run(Options {
        checkpoint: args.checkpoint.clone(),
        output: alternate.clone(),
        groups: args.groups.clone(),
        tokenizer: args.tokenizer.clone(),
        epochs: 2,
        ..args
    })?;
    let mut changed = Bundle::open(&args.output)?;
    changed.state.as_mut().unwrap()["seed"] = json!(123);
    args.checkpoint = root.join("same-weights");
    args.output = root.join("rejected");
    let id = changed.publish_with_identity(&args.checkpoint)?;
    assert_eq!(
        id.model_sha256,
        session.identity.as_ref().unwrap().model_sha256
    );
    assert!(
        session
            .update(&args, true)
            .unwrap_err()
            .to_string()
            .contains("previously published")
    );
    args.checkpoint = alternate;
    assert!(
        session
            .update(&args, true)
            .unwrap_err()
            .to_string()
            .contains("previously published")
    );
    assert!(!args.output.exists());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn worker_rejects_wrong_paths_and_ties_before_device_start() -> Result<()> {
    use clap::Parser;
    let cmd = [
        "rust_agent",
        "grpo",
        "checkpoint",
        "tokenizer",
        "groups",
        "output",
        "--worker",
    ];
    assert!(crate::Cli::try_parse_from(cmd).is_err());
    assert!(crate::Cli::try_parse_from(cmd.into_iter().chain(["--cuda"])).is_err());
    assert!(crate::Cli::try_parse_from(cmd.into_iter().chain(["--persistent"])).is_err());
    crate::Cli::try_parse_from(cmd.into_iter().chain(["--cuda", "--persistent"]))?;
    let root = PathBuf::from("target").join(format!("grpo-requests-{}", rand::random::<u64>()));
    let args = fixture(&root, false)?;
    let mut group: serde_json::Value = serde_json::from_slice(&fs::read(&args.groups)?)?;
    group["candidates"][1]["reward"] = json!(1.);
    fs::write(&args.groups, format!("{group}\n"))?;
    for output in [root.join("wrong"), args.output.clone()] {
        let request = json!({"checkpoint":args.checkpoint,"groups":args.groups,"output":output});
        let mut out = Vec::new();
        let err = worker::serve(
            Options {
                worker: true,
                cuda: true,
                checkpoint: args.checkpoint.clone(),
                output: args.output.clone(),
                tokenizer: args.tokenizer.clone(),
                groups: args.groups.clone(),
                ..args
            },
            request.to_string().as_bytes(),
            &mut out,
        )
        .unwrap_err()
        .to_string();
        let expected = if output == args.output {
            "eligible group"
        } else {
            "command paths"
        };
        assert!(err.contains(expected), "{err}");
        assert!(out.is_empty() && !output.exists());
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a free CUDA device"]
fn worker_matches_resumed_cuda_across_padded_widths() -> Result<()> {
    let root = PathBuf::from("target").join(format!("grpo-worker-{}", rand::random::<u64>()));
    let args = fixture(&root, true)?;
    let mut long: serde_json::Value = serde_json::from_slice(&fs::read(&args.groups)?)?;
    long["prompt_ids"] = json!(vec![97; 65]);
    fs::write(root.join("long"), format!("{long}\n"))?;
    let mut commands = String::new();
    let mut expected = args.checkpoint.clone();
    let mut previous = args.checkpoint.clone();
    for (idx, file) in ["groups.jsonl", "groups.jsonl", "long", "groups.jsonl"]
        .into_iter()
        .enumerate()
    {
        let groups = root.join(file);
        let next = root.join(format!("control-{idx}"));
        run(Options {
            checkpoint: expected,
            tokenizer: args.tokenizer.clone(),
            groups: groups.clone(),
            output: next.clone(),
            ..args
        })?;
        expected = next;
        let output = if idx == 0 {
            args.output.clone()
        } else {
            root.join(format!("worker-{idx}"))
        };
        let req = json!({"checkpoint":previous,"groups":groups,"output":output});
        commands.push_str(&format!("{req}\n"));
        previous = output;
    }
    let mut replies = Vec::new();
    worker::serve(
        Options {
            worker: true,
            ..args
        },
        commands.as_bytes(),
        &mut replies,
    )?;
    let lines: Vec<serde_json::Value> = std::str::from_utf8(&replies)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    assert_eq!(lines.len(), 4);
    for (i, (width, reused)) in [(64, false), (64, true), (128, false), (64, false)]
        .into_iter()
        .enumerate()
    {
        assert_eq!(
            lines[i],
            json!({"step":i+1,"worker":"ok","width":width,"reused":reused})
        );
    }
    persistent::verify(&previous)?;
    let (state, _) = load(&previous)?;
    assert_eq!((state.step, state.next_row, state.valid_tokens), (4, 8, 8));
    compare(&expected, &previous, true)?;
    fs::remove_dir_all(root)?;
    Ok(())
}
