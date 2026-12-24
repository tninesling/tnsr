mod continuity;
use super::batch::Group;
use super::*;
use std::fs;
use tnsr::{nn::RotaryDecoderConfig, tensor::Parameter};

fn pair() -> serde_json::Value {
    json!({
        "version":1,"id":"simple","prompt_ids":[257,97],"temperature":0.8,
        "candidates":[
            {"response_ids":[98,258],"reward":1.0,"old_logprobs":[-1.,-2.]},
            {"response_ids":[99],"reward":0.0,"old_logprobs":[-0.5]}
        ]
    })
}

#[test]
fn align_shifted_responses_and_average_per_completion() -> Result<()> {
    let mut group: Group = serde_json::from_value(pair())?;
    assert!(group.prepare(8, 269, 0.)?);
    let batch = Batch {
        groups: vec![group],
        width: 4,
        tied: 0,
    };
    let mut rows = batch.rows(4, 0.);
    let (first, ids) = rows.next().unwrap();
    assert_eq!(ids["tokens"], [257, 97, 98, 258]);
    assert_eq!(ids["targets"], [97, 98, 258, 0]);
    assert_eq!(first["old"], [0., -1., -2., 0.]);
    assert_eq!(first["weight"], [0., 0.25, 0.25, 0.]);
    assert_eq!(first["advantage"], [1.; 4]);
    assert_eq!(first["inv_temperature"], [1.25]);
    let (second, _) = rows.next().unwrap();
    assert_eq!(second["weight"], [0., 0.5, 0., 0.]);
    assert_eq!(second["advantage"], [-1.; 4]);
    Ok(())
}

#[test]
fn reject_misaligned_and_skip_tied() -> Result<()> {
    let mut group: Group = serde_json::from_value(pair())?;
    assert!(group.prepare(8, 269, 0.01).is_err());
    assert!(group.prepare(3, 269, 0.).is_err());
    assert!(group.prepare(8, 258, 0.).is_err());
    let mut value = pair();
    value["candidates"][0]["reward"] = json!(0.);
    let mut group: Group = serde_json::from_value(value.clone())?;
    assert!(!group.prepare(8, 269, 0.)?);
    value["candidates"][0]["old_logprobs"] = json!([-1.]);
    let mut group: Group = serde_json::from_value(value)?;
    assert!(group.prepare(8, 269, 0.).is_err());
    Ok(())
}

#[test]
fn clipped_surrogate_reference_and_mask_gradients() -> Result<()> {
    // Negative advantages only clip below 1-eps; positive ones only above 1+eps.
    let x = vec![-0.7, -0.7, -1.4, -1.4, -1., -999.];
    let p = Parameter::new(x.clone(), vec![1, 6]);
    let mut feeds = HashMap::from([
        ("weight".to_owned(), vec![1., 1., 1., 1., 1., 0.]),
        ("old".to_owned(), vec![-1., -1., -1., -1., -1., 0.]),
        ("advantage".to_owned(), vec![1., -1., 1., -1., 1., 1.]),
    ]);
    for beta in [0., 0.2] {
        if beta > 0. {
            feeds.insert(
                "reference".to_owned(),
                vec![-1.2, -1.2, -1.2, -1.2, -1.2, 0.],
            );
        }
        let expression = objective(p.clone().into(), 0.2, beta);
        let mut graph = TensorGraph::new();
        let root = graph.add_expr(&expression, false);
        let graph = graph.with_gradients(root);
        let mut cpu = SimpleExecutor::new();
        cpu.execute(&graph, feeds.clone())?;
        let gradients = cpu.get_gradients(&graph);
        let grad = &gradients[&p.id()];
        assert_eq!(grad[5], 0.);
        if beta == 0. {
            assert_eq!(grad[0], 0.);
            assert_eq!(grad[3], 0.);
            assert!(grad[1] > 1. && grad[2] < 0.);
        }
        let eps = 1e-3;
        for i in 0..x.len() {
            let eval = |shift| -> Result<f32> {
                let mut values = x.clone();
                values[i] += shift;
                let obj = objective(Tensor::constant(values, vec![1, 6]), 0.2, beta);
                Ok(SimpleExecutor::new().execute(&obj.into(), feeds.clone())?[0])
            };
            let numerical = (eval(eps)? - eval(-eps)?) / (2. * eps);
            assert!(
                (grad[i] - numerical).abs() < 4e-4,
                "{i} {:?} {numerical}",
                grad[i]
            );
        }
    }
    Ok(())
}

fn logs(model: &RotaryDecoder) -> Result<Vec<f32>> {
    let ids = IndexTensor::constant(vec![257, 97], vec![1, 2])?;
    let logits = model.forward(ids, ValueDType::F32)?.narrow(1, 1, 1) * 1.25;
    let logits = SimpleExecutor::new().execute(&logits.into(), HashMap::new())?;
    let norm = logits.iter().map(|x| x.exp()).sum::<f32>().ln();
    Ok(logits.into_iter().map(|x| x - norm).collect())
}

#[test]
fn decoder_update_raises_rewarded_log_odds_and_loads_checkpoint() -> Result<()> {
    for layer_loop in [
        None,
        Some(tnsr::nn::LayerLoop {
            start: 0,
            end: 1,
            repeats: 2,
        }),
    ] {
        check_checkpoint_update(layer_loop, tnsr_lm::Attention::default())?;
    }
    Ok(())
}

#[test]
fn grouped_window_policy_survives_checkpoint_and_update() -> Result<()> {
    check_checkpoint_update(
        Some(tnsr::nn::LayerLoop {
            start: 0,
            end: 1,
            repeats: 2,
        }),
        tnsr_lm::Attention {
            window: Some(1),
            global_every: Some(2),
            kv_heads: Some(1),
        },
    )
}

fn check_checkpoint_update(
    layer_loop: Option<tnsr::nn::LayerLoop>,
    attention: tnsr_lm::Attention,
) -> Result<()> {
    let base = RotaryDecoderConfig {
        vocab: 269,
        layer_loop,
        layers: 1,
        width: 8,
        heads: if attention.kv_heads.is_some() { 2 } else { 1 },
        hidden: 16,
        max_sequence: 8,
        ..RotaryDecoderConfig::RUST_126M
    };
    let model = RotaryDecoder::new(tnsr_lm::ModelConfig { base, attention }, 42)?;
    let before = logs(&model)?;
    let root = PathBuf::from("target").join(format!("grpo-test-{}", rand::random::<u64>()));
    let checkpoint = root.join("start");
    let output = root.join("next");
    let tokenizer = PathBuf::from("integrations/rust_agent/fixtures/tokenizer.json");
    let groups = root.join("rollouts.jsonl");
    model.parameters().save(
        checkpoint.join("model"),
        serde_json::to_value(model.config())?,
    )?;
    fs::write(
        checkpoint.join("state.json"),
        serde_json::to_vec(&json!({
            "version":crate::checkpoint_version(model.config()),"tokenizer_sha256":dataset::sha256(&tokenizer)?,
            "dataset_sha256":"fixture","split_sha256":dataset::split_hash(),
            "sequence":8,"seed":42,"step":1,"valid_tokens":1,"padded_positions":0,
            "next_row":1,"rows_per_update":1,"schedule":{},"optimizer":{}
        }))?,
    )?;
    let mut group = pair();
    group["candidates"][0]["response_ids"] = json!([98]);
    for (i, action) in [98, 99].into_iter().enumerate() {
        group["candidates"][i]["old_logprobs"] = json!([before[action]]);
        group["candidates"][i]["ref_logprobs"] = json!([before[action]]);
    }
    let options = || Options {
        persistent: false,
        checkpoint: checkpoint.clone(),
        tokenizer: tokenizer.clone(),
        groups: groups.clone(),
        output: output.clone(),
        lr: 0.001,
        beta: 0.1,
        epochs: 2,
        clip: 0.2,
        #[cfg(feature = "cuda")]
        cuda: false,
        #[cfg(feature = "cuda")]
        worker: false,
    };
    let mut tied = group.clone();
    tied["id"] = json!("tied");
    tied["candidates"][1]["reward"] = json!(1.);
    fs::write(&groups, format!("{tied}\n"))?;
    run(options())?;
    assert!(!output.exists());
    fs::write(&groups, format!("{group}\n{tied}\n"))?;
    run(options())?;
    assert!(run(options()).is_err());
    let (state, restored) = load(&output)?;
    assert_eq!(
        (state.step, state.valid_tokens, state.rows_per_update),
        (2, 4, 2)
    );
    assert_eq!(restored.config().layer_loop, layer_loop);
    assert_eq!(restored.config().attention, attention);
    assert_eq!(state.version, crate::checkpoint_version(model.config()));
    let after = logs(&restored)?;
    assert!(after[98] - after[99] > before[98] - before[99]);
    if state.version == 3 {
        let mut wrong_version = state;
        wrong_version.version = 2;
        fs::write(
            output.join("state.json"),
            serde_json::to_vec(&wrong_version)?,
        )?;
        assert!(load(&output).is_err());
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

/// Exercises streaming attention and the mixed backward plan on real hardware.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a free CUDA device"]
fn cuda_grpo_raises_rewarded_log_odds() -> Result<()> {
    let model = RotaryDecoder::new(
        RotaryDecoderConfig {
            vocab: 512,
            layers: 1,
            width: 128,
            heads: 2,
            hidden: 256,
            max_sequence: 64,
            ..RotaryDecoderConfig::RUST_126M
        },
        42,
    )?;
    let before = logs(&model)?;
    let mut group = pair();
    group["candidates"][0]["response_ids"] = json!([98]);
    for (i, action) in [98, 99].into_iter().enumerate() {
        group["candidates"][i]["old_logprobs"] = json!([before[action]]);
        group["candidates"][i]["ref_logprobs"] = json!([before[action]]);
    }
    let mut group: Group = serde_json::from_value(group)?;
    let args = Options {
        persistent: false,
        checkpoint: PathBuf::new(),
        tokenizer: PathBuf::new(),
        groups: PathBuf::new(),
        output: PathBuf::new(),
        lr: 1e-4,
        clip: 0.2,
        beta: 0.1,
        epochs: 1,
        cuda: true,
        worker: false,
    };
    assert!(group.prepare(64, 512, args.beta)?);
    let batch = Batch {
        groups: vec![group],
        tied: 0,
        width: 2,
    };
    assert_eq!(
        gpu::Session::new(&model, &args, Resume::default())?
            .update(&model, &batch, &args)?
            .0,
        64
    );
    let after = logs(&model)?;
    assert!(after[98] - after[99] > before[98] - before[99]);
    Ok(())
}
