use super::*;

fn fixture_model(directory: &Path) -> Model {
    let weights = directory
        .parent()
        .unwrap()
        .join("safetensors")
        .join(directory.file_name().unwrap());
    Model::load(&weights).unwrap()
}

fn check(backend: &str) {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/forty_five/fixtures/tiny");
    let model = fixture_model(&directory);
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("reference.json")).unwrap()).unwrap();
    let batch: Observations = serde_json::from_value(reference["batch"].clone()).unwrap();
    let mut worker = Worker {
        model,
        backend: backend.into(),
        predictions: HashMap::new(),
        trainer: None,
    };
    let actual = worker.infer(&batch).unwrap();
    for field in ["logits", "values"] {
        let flatten = |value: &serde_json::Value| -> Vec<f32> {
            if field == "logits" {
                value
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|row| {
                        row.as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_f64().unwrap() as f32)
                    })
                    .collect()
            } else {
                value
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect()
            }
        };
        for (a, b) in flatten(&actual[field])
            .iter()
            .zip(flatten(&reference[field]))
        {
            assert!((a - b).abs() < 2e-5, "{field}: {a} != {b}");
        }
    }
    assert_eq!(actual, worker.infer(&batch).unwrap());
    assert_eq!(worker.predictions.len(), 1);
}
#[test]
fn cpu_forty_five_model_parity() {
    check("cpu");
}
#[cfg(feature = "cuda")]
#[test]
fn cuda_forty_five_model_parity() {
    if let Err(error) = runtime("cuda") {
        assert_ne!(
            std::env::var("TNSR_REQUIRE_CUDA").as_deref(),
            Ok("1"),
            "{error:#}"
        );
        return;
    }
    check("cuda");
}

fn check_ppo(backend: &str, fixture: &str, tree_reductions: bool, cuda_graphs: bool) {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples/forty_five/fixtures")
        .join(fixture);
    let model = fixture_model(&directory);
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("ppo.json")).unwrap()).unwrap();
    let batch = serde_json::from_value(reference["batch"].clone()).unwrap();
    let mut settings: forty_five::ppo::Settings =
        serde_json::from_value(reference["settings"].clone()).unwrap();
    settings.tree_reductions = tree_reductions;
    settings.cuda_graphs = cuda_graphs;
    let mut trainer = forty_five::ppo::Trainer::new(&settings, backend.into()).unwrap();
    for (step, expected) in reference["steps"].as_array().unwrap().iter().enumerate() {
        let actual = trainer.step(&model, &batch, &settings, true).unwrap();
        for (key, value) in expected["metrics"].as_object().unwrap() {
            let a = actual["metrics"][key].as_f64().unwrap();
            let b = value.as_f64().unwrap();
            assert!((a - b).abs() < 3e-5, "{key}: {a} != {b}");
        }
        for (name, entry) in model.parameters.iter() {
            for field in ["gradients", "weights"] {
                let observed: Vec<f32> = if field == "gradients" {
                    serde_json::from_value(actual[field][name].clone()).unwrap()
                } else {
                    entry.parameter.values().unwrap()
                };
                let expected: Vec<f32> =
                    serde_json::from_value(expected[field][name].clone()).unwrap();
                assert_eq!(observed.len(), expected.len());
                for (a, b) in observed.iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 2e-6,
                        "step {step} {name} {field}: {a} != {b}"
                    );
                }
            }
        }
        assert_eq!(actual["compiled_shapes"], 2);
        if cuda_graphs && step > 0 {
            assert_eq!(
                actual["cuda_graphs"]["active_shapes"], 2,
                "{}",
                actual["cuda_graphs"]
            );
            assert_eq!(
                actual["cuda_graphs"]["fallbacks"], 0,
                "{}",
                actual["cuda_graphs"]
            );
        }
        let mut changed = settings.clone();
        changed.tree_reductions = !tree_reductions;
        assert!(trainer.step(&model, &batch, &changed, false).is_err());
        changed = settings.clone();
        changed.cuda_graphs = !cuda_graphs;
        assert!(trainer.step(&model, &batch, &changed, false).is_err());
        changed = settings.clone();
        changed.tf32x3 = !settings.tf32x3;
        assert!(trainer.step(&model, &batch, &changed, false).is_err());
        let rates = trainer.advance_schedule(step + 1).unwrap();
        for (index, key) in ["policy_learning_rate", "value_learning_rate"]
            .iter()
            .enumerate()
        {
            assert!(
                (rates[key].as_f64().unwrap()
                    - expected["learning_rates"][index].as_f64().unwrap())
                .abs()
                    < 1e-10
            );
        }
    }
}
#[test]
fn cpu_forty_five_ppo_parity() {
    check_ppo("cpu", "tiny", false, false);
    check_ppo("cpu", "tiny-separate", false, false);
}
#[cfg(feature = "cuda")]
#[test]
fn cuda_forty_five_ppo_parity() {
    if let Err(error) = runtime("cuda") {
        assert_ne!(
            std::env::var("TNSR_REQUIRE_CUDA").as_deref(),
            Ok("1"),
            "{error:#}"
        );
        return;
    }
    check_ppo("cuda", "tiny", false, false);
    check_ppo("cuda", "tiny-separate", false, false);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_forty_five_tree_ppo_parity() {
    if let Err(error) = runtime("cuda") {
        assert_ne!(
            std::env::var("TNSR_REQUIRE_CUDA").as_deref(),
            Ok("1"),
            "{error:#}"
        );
        return;
    }
    check_ppo("cuda", "tiny", true, false);
    check_ppo("cuda", "tiny-separate", true, false);
}

#[test]
fn cpu_ppo_rejects_tree_policy() {
    let settings = forty_five::ppo::Settings {
        tree_reductions: true,
        ..Default::default()
    };
    assert!(forty_five::ppo::Trainer::new(&settings, "cpu".into()).is_err());
    let settings = forty_five::ppo::Settings {
        tf32x3: true,
        ..Default::default()
    };
    assert!(forty_five::ppo::Trainer::new(&settings, "cpu".into()).is_err());
}

#[test]
fn separate_critic_gradient_isolation() {
    let directory =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/forty_five/fixtures/tiny-separate");
    let model = fixture_model(&directory);
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("ppo.json")).unwrap()).unwrap();
    let batch: forty_five::ppo::Batch = serde_json::from_value(reference["batch"].clone()).unwrap();
    for value_only in [false, true] {
        let (logits, values) = model.forward(batch.observations.token_ids.len()).unwrap();
        let loss = if value_only {
            values.mean_all()
        } else {
            logits.mean_all()
        };
        let graph: TensorGraph<f32> = loss.into();
        let output = *graph.toposort().last().unwrap();
        let graph = graph.with_gradients(output);
        let mut executor = tnsr::SimpleExecutor::new();
        let feeds = batch.observations.inputs(&model.config).unwrap();
        executor
            .execute_with_indices(&graph, feeds.floats, feeds.indices)
            .unwrap();
        let gradients = executor.get_gradients(&graph);
        let mut active = false;
        for (name, entry) in model.parameters.iter() {
            if let Some(gradient) = gradients.get(&entry.parameter.id()) {
                assert!(gradient.iter().all(|x| x.is_finite()), "{name}");
                if (entry.group == "value") != value_only {
                    assert!(
                        gradient.iter().all(|x| *x == 0.),
                        "gradient leaked into {name}"
                    );
                } else {
                    active |= gradient.iter().any(|x| *x != 0.);
                }
            }
        }
        assert!(active);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_forty_five_graph_ppo_parity() {
    if let Err(error) = runtime("cuda") {
        assert_ne!(
            std::env::var("TNSR_REQUIRE_CUDA").as_deref(),
            Ok("1"),
            "{error:#}"
        );
        return;
    }
    check_ppo("cuda", "tiny", false, true);
    check_ppo("cuda", "tiny-separate", false, true);
}

#[test]
fn auxiliary_match_value_uses_real_rows_and_preserves_hand_predictions() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/forty_five/fixtures/tiny");
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("ppo.json")).unwrap()).unwrap();
    let mut batch: forty_five::ppo::Batch =
        serde_json::from_value(reference["batch"].clone()).unwrap();
    let mut settings: forty_five::ppo::Settings =
        serde_json::from_value(reference["settings"].clone()).unwrap();
    settings.match_value_coef = 0.2;
    settings.pad_microbatches = true;
    let mut worker = Worker {
        model: fixture_model(&directory),
        backend: "cpu".into(),
        predictions: HashMap::new(),
        trainer: None,
    };
    let original = worker.infer(&batch.observations).unwrap();
    worker.predictions.clear();
    worker.model.config.use_match_value = true;
    let width = worker.model.config.token_dim / 2;
    worker
        .model
        .parameters
        .insert(
            "match_value.weight".into(),
            vec![0.; width],
            vec![1, width],
            "value".into(),
        )
        .unwrap();
    worker
        .model
        .parameters
        .insert("match_value.bias".into(), vec![0.], vec![1], "value".into())
        .unwrap();
    worker.model.validate().unwrap();
    let n = batch.actions.len();
    let new = worker.infer(&batch.observations).unwrap();
    assert_eq!(original["logits"], new["logits"]);
    assert_eq!(original["values"], new["values"]);
    assert_eq!(new["match_values"], serde_json::json!(vec![0.5; n]));
    let mut trainer = forty_five::ppo::Trainer::new(&settings, "cpu".into()).unwrap();
    assert!(
        trainer
            .step(&worker.model, &batch, &settings, false)
            .is_err()
    );
    batch.match_targets = Some(vec![1.1; n]);
    assert!(
        trainer
            .step(&worker.model, &batch, &settings, false)
            .is_err()
    );
    let mut targets = vec![1.; n];
    targets[n - 1] = 0.5;
    batch.match_targets = Some(targets);
    let result = trainer
        .step(&worker.model, &batch, &settings, true)
        .unwrap();
    let expected = 0.25 * (n - 1) as f64 / n as f64;
    assert!((result["metrics"]["match_value_loss"].as_f64().unwrap() - expected).abs() < 1e-6);
    assert!(result["gradients"]["match_value.bias"][0].as_f64().unwrap() < 0.);
    assert!(
        worker.infer(&batch.observations).unwrap()["match_values"][0]
            .as_f64()
            .unwrap()
            > 0.5
    );
}

fn match_fixture() -> Result<(Worker, forty_five::ppo::Batch, forty_five::ppo::Settings)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/forty_five/fixtures/tiny");
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("ppo.json"))?)?;
    let mut batch: forty_five::ppo::Batch = serde_json::from_value(reference["batch"].clone())?;
    let mut settings: forty_five::ppo::Settings =
        serde_json::from_value(reference["settings"].clone())?;
    settings.match_value_coef = 0.2;
    settings.pad_microbatches = true;
    let mut model = Model::load(&dir)?;
    assert!(
        serde_json::to_value(&model.config)?
            .get("match_prior")
            .is_none()
    );

    // Expand the fixture's vocabulary and zero the residual projection.
    model.config.token_vocab_size = 638;
    model.config.use_match_value = true;
    let mut parameters = tnsr::parameters::NamedParameters::default();
    for (name, entry) in model.parameters.iter() {
        let mut values = entry.parameter.values()?;
        let mut shape = entry.parameter.shape().clone();
        if name == "token_encoder.token_embedding.weight" {
            shape[0] = model.config.token_vocab_size;
            values.resize(shape[0] * shape[1], 0.);
        }
        parameters.insert(name.into(), values, shape, entry.group.clone())?;
    }
    let width = model.config.token_dim / 2;
    parameters.insert(
        "match_value.weight".into(),
        vec![0.; width],
        vec![1, width],
        "value".into(),
    )?;
    parameters.insert("match_value.bias".into(), vec![0.], vec![1], "value".into())?;
    model.parameters = parameters;
    model.validate()?;
    let worker = Worker {
        model,
        backend: "cpu".into(),
        predictions: HashMap::new(),
        trainer: None,
    };
    for (i, ids) in batch.observations.token_ids.iter_mut().enumerate() {
        ids[2] = 8 + (i % 4) as u32;
        ids[4..6].copy_from_slice(if i % 2 == 0 { &[637, 632] } else { &[632, 637] });
    }
    Ok((worker, batch, settings))
}

#[test]
fn match_prior_changes_only_match_predictions_and_residual_loss() -> Result<()> {
    let (mut worker, mut batch, settings) = match_fixture()?;
    let n = batch.actions.len();
    let neutral = worker.infer(&batch.observations)?;
    worker.predictions.clear();
    let mut table = vec![0.5; 59 * 59];
    let slot = 58 * 59 + 53;
    table[slot] = 1.;
    worker.model.config.match_prior = Some(table.clone());
    assert!(worker.model.validate().is_err());
    table[slot] = 0.75;
    worker.model.config.match_prior = Some(table);
    worker.model.validate()?;
    let predicted = worker.infer(&batch.observations)?;
    assert_eq!(neutral["logits"], predicted["logits"]);
    assert_eq!(neutral["values"], predicted["values"]);
    let targets: Vec<_> = (0..n).map(|i| if i % 2 == 0 { 1. } else { 0. }).collect();
    for (i, &target) in targets.iter().enumerate() {
        let expected = 0.25 + 0.5 * f64::from(target);
        assert!((predicted["match_values"][i].as_f64().unwrap() - expected).abs() < 1e-6);
    }
    batch.match_targets = Some(targets);
    let mut trainer = forty_five::ppo::Trainer::new(&settings, "cpu".into())?;
    let result = trainer.step(&worker.model, &batch, &settings, true)?;
    assert!((result["metrics"]["match_value_loss"].as_f64().unwrap() - 0.0625).abs() < 1e-6);
    Ok(())
}

#[test]
fn match_prior_survives_weights_and_ppo_restart() -> Result<()> {
    use forty_five::ppo::Trainer;

    let (mut worker, mut batch, settings) = match_fixture()?;
    // Distinct interior probabilities catch rounding and axis swaps, even in
    // cells that the small training batch never visits.
    let prior: Vec<f32> = (1u16..=59 * 59).map(|i| f32::from(i) / 3482.).collect();
    worker.model.config.match_prior = Some(prior.clone());
    batch.match_targets = Some(vec![0.5; batch.actions.len()]);
    let root = tempfile::tempdir()?;
    let weights = root.path().join("weights");
    worker.model.weights()?.publish(&weights)?;
    let model = Model::load(&weights)?;
    assert_eq!(model.config.match_prior.as_ref(), Some(&prior));

    let mut trainer = Trainer::new(&settings, "cpu".into())?;
    trainer.step(&model, &batch, &settings, false)?;
    trainer.advance_schedule(1)?;
    let checkpoint = root.path().join("checkpoint");
    trainer.checkpoint(&model, &checkpoint)?;
    let (restored, mut resumed) = Trainer::resume(&checkpoint, "cpu", Some(&settings))?;
    assert_eq!(restored.config.match_prior.as_ref(), Some(&prior));
    assert_eq!(trainer.checkpoint_status(), resumed.checkpoint_status());
    assert_eq!(
        trainer.optimizer_state(&model)?,
        resumed.optimizer_state(&restored)?
    );

    let expected = trainer.step(&model, &batch, &settings, false)?;
    let actual = resumed.step(&restored, &batch, &settings, false)?;
    assert!(expected["metrics"]["match_value_loss"].is_number());
    assert_eq!(expected["metrics"], actual["metrics"]);
    // The descriptor binds all weights, both Adam moment groups and the
    // serialized prior and trainer settings after the next update.
    let uninterrupted = root.path().join("uninterrupted");
    let restarted = root.path().join("restarted");
    trainer.checkpoint(&model, &uninterrupted)?;
    resumed.checkpoint(&restored, &restarted)?;
    assert_eq!(
        std::fs::read(uninterrupted.join("checkpoint.sha256"))?,
        std::fs::read(restarted.join("checkpoint.sha256"))?
    );
    Ok(())
}
