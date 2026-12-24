//! Fixture-only PPO migration. The worker keeps its existing write format.
use super::*;
use safetensors::SafeTensors;
use std::env;
use std::process::Command;
use tnsr::training::checkpoint::CheckpointWriter;
use tnsr_io::{Bundle, Snapshot};

const APPLICATION: &str = "forty-five-ppo";

fn snapshot(model: &Model, trainer: &Trainer) -> Result<Bundle> {
    let (optimizer, state) = trainer.optimizer_snapshot(model)?;
    Ok(Bundle {
        application: APPLICATION.into(),
        model: Snapshot::capture(&model.parameters)?,
        config: serde_json::to_value(&model.config)?,
        optimizer: Some(Snapshot::capture(&optimizer)?),
        state: Some(serde_json::to_value(state)?),
    })
}

fn restore(bundle: Bundle, backend: &str, settings: &Settings) -> Result<(Model, Trainer)> {
    let state = bundle.state.context("missing PPO state")?;
    // Settings has defaults for incoming worker requests. A resume must
    // explicitly provide every setting, even one matching its default.
    ensure!(
        state.get("schedule_update").is_some()
            && state["settings"] == serde_json::to_value(settings)?,
        "incomplete or incompatible PPO settings/schedule"
    );
    let optimizer = bundle.optimizer.context("missing Adam moments")?;
    ensure!(
        bundle.model.layout.aliases.is_empty() && optimizer.layout.aliases.is_empty(),
        "unexpected tied PPO tensors"
    );
    let model = Model {
        config: serde_json::from_value(bundle.config)?,
        parameters: bundle.model.load_weights()?,
        mixed_bf16: false,
        packed_ffn_rows: None,
    };
    model.validate()?;
    Trainer::restore(
        model,
        optimizer.load_weights()?,
        serde_json::from_value(state)?,
        backend,
    )
}

// Export again immediately after restore, then after a real update. The
// comparison includes both Adam groups and the schedule at both boundaries.
fn record(
    directory: &Path,
    model: &Model,
    trainer: &mut Trainer,
    batch: &Batch,
    settings: &Settings,
) -> Result<Value> {
    assert_eq!(trainer.steps, 2);
    assert_eq!(trainer.schedule_update, Some(1));
    let mut writer = CheckpointWriter::default();
    let mut export = |step: &str, trainer: &Trainer| -> Result<()> {
        let path = directory.join(step);
        writer.submit(|| {
            let bundle = snapshot(model, trainer)?;
            Ok(move || bundle.publish(&path))
        })?;
        // Verify against the live trainer before allowing the next mutation.
        writer.finish()?;
        check_standard_files(&directory.join(step), model, trainer)
    };
    export("two", trainer)?;
    let step = trainer.step(model, batch, settings, false)?;
    assert_eq!(step["optimizer_steps"], 3);
    let result = json!({
        "metrics": step["metrics"],
        "gradient_norm_before_clip": step["gradient_norm_before_clip"],
        "gradient_scale": step["gradient_scale"],
        "schedule": trainer.advance_schedule(2)?,
    });
    assert!(result["metrics"]["loss"].is_number());
    assert!(result["gradient_norm_before_clip"].is_number());
    assert!(result["gradient_scale"].is_number());
    export("three", trainer)?;
    fs::write(directory.join("result.json"), serde_json::to_vec(&result)?)?;
    Ok(result)
}

// Check exact FP32 bits directly against live weights and moments, without
// going through the tnsr reader or the optimizer snapshot helper.
fn check_standard_files(directory: &Path, model: &Model, trainer: &Trainer) -> Result<()> {
    let model_bytes = fs::read(directory.join("model.safetensors"))?;
    let weights = SafeTensors::deserialize(&model_bytes)?;
    let optimizer_bytes = fs::read(directory.join("optimizer.safetensors"))?;
    let moments = SafeTensors::deserialize(&optimizer_bytes)?;
    assert_eq!(weights.len(), model.parameters.iter().count());
    assert_eq!(moments.len(), 2 * weights.len());
    trainer.visit_moments(model, |name, entry, first, second| {
        let values = entry.parameter.values()?;
        for (source, key, expected) in [
            (&weights, name.to_owned(), values.as_slice()),
            (&moments, format!("first.{name}"), first),
            (&moments, format!("second.{name}"), second),
        ] {
            let tensor = source.tensor(&key)?;
            assert_eq!(tensor.dtype(), safetensors::Dtype::F32);
            assert_eq!(tensor.shape(), entry.parameter.shape());
            ensure!(
                tensor
                    .data()
                    .iter()
                    .copied()
                    .eq(expected.iter().flat_map(|v| v.to_le_bytes())),
                "{key} changed during export"
            );
        }
        Ok(())
    })
}

fn reject_incompatible(directory: &Path, settings: &Settings) -> Result<()> {
    let original = Bundle::resume(directory, APPLICATION)?;
    let mut changed = settings.clone();
    changed.scheduler_updates += 1;
    assert!(restore(original.clone(), "cpu", &changed).is_err());
    assert!(restore(original.clone(), "cuda", settings).is_err());
    let mut invalid = original.clone();
    invalid.state.as_mut().unwrap()["schedule_update"] = json!(settings.scheduler_updates + 1);
    assert!(restore(invalid, "cpu", settings).is_err());
    let mut invalid = original.clone();
    invalid
        .model
        .layout
        .aliases
        .insert("extra".into(), "bid_head.bias".into());
    assert!(restore(invalid, "cpu", settings).is_err());
    let mut invalid = original;
    invalid
        .optimizer
        .as_mut()
        .unwrap()
        .layout
        .groups
        .insert("first.bid_head.bias".into(), "value".into());
    assert!(restore(invalid, "cpu", settings).is_err());
    Ok(())
}

#[test]
fn safetensors_cold_restart_matches_legacy_and_uninterrupted() -> Result<()> {
    // Invoke this same libtest executable once per cold restart. Children
    // have no model, optimizer, compiled graph or parameter IDs from step two.
    if let Some(root) = env::var_os("TNSR_PPO_TEST_ROOT") {
        let root = Path::new(&root);
        let (_, batch, settings) = fixture(&env::var("TNSR_PPO_TEST_FIXTURE")?)?;
        let case = env::var("TNSR_PPO_TEST_CASE")?;
        let (model, mut trainer) = match case.as_str() {
            "legacy" => Trainer::resume(&root.join("old"), "cpu")?,
            "converted" => restore(
                Bundle::resume(&root.join("legacy/two"), APPLICATION)?,
                "cpu",
                &settings,
            )?,
            _ => anyhow::bail!("unexpected restart case"),
        };
        assert!(trainer.compiled.is_empty());
        record(&root.join(case), &model, &mut trainer, &batch, &settings)?;
        return Ok(());
    }
    for name in ["tiny", "tiny-separate"] {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let (source, batch, settings) = fixture(name)?;
        let model = Model::load(&source)?;
        let mut trainer = Trainer::new(&settings, "cpu".into())?;
        for _ in 0..2 {
            trainer.step(&model, &batch, &settings, false)?;
        }
        trainer.advance_schedule(1)?;
        trainer.checkpoint(&model, &root.join("old"))?;
        let reference = root.join("uninterrupted");
        let result = record(&reference, &model, &mut trainer, &batch, &settings)?;
        let count = model.parameters.iter().count();
        reject_incompatible(&reference.join("two"), &settings)?;
        for case in ["legacy", "converted"] {
            let child = Command::new(env::current_exe()?)
                .arg("--exact")
                .arg("forty_five::ppo::checkpoint::migration::safetensors_cold_restart_matches_legacy_and_uninterrupted")
                .env("TNSR_PPO_TEST_ROOT", root)
                .env("TNSR_PPO_TEST_FIXTURE", name)
                .env("TNSR_PPO_TEST_CASE", case)
                .output()?;
            ensure!(
                child.status.success(),
                "{name} {case} restart failed ({}): {}{}",
                child.status,
                String::from_utf8_lossy(&child.stdout),
                String::from_utf8_lossy(&child.stderr)
            );
            let actual = root.join(case);
            assert_eq!(
                fs::read_to_string(reference.join("result.json"))?,
                fs::read_to_string(actual.join("result.json"))?
            );
            for step in ["two", "three"] {
                // Payloads and descriptor are deterministic. Compare bytes
                // directly, including sign bits on zero and all file hashes.
                for file in fs::read_dir(reference.join(step))? {
                    let file = file?;
                    let path = actual.join(step).join(file.file_name());
                    ensure!(
                        fs::read(file.path())? == fs::read(&path)?,
                        "checkpoint differs: {}",
                        path.display()
                    );
                }
            }
        }
        println!(
            "{name}: {count} parameters, {} Adam tensors, step 3 loss={}, gradient norm={}, exact steps 2/3 across uninterrupted, legacy and converted",
            2 * count,
            result["metrics"]["loss"],
            result["gradient_norm_before_clip"]
        );
        fs::write(root.join("old/checkpoint.json"), b"corrupt")?;
        assert!(Trainer::resume(&root.join("old"), "cpu").is_err());
    }
    Ok(())
}
