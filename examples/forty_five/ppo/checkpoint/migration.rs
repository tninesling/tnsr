//! Replay legacy and converted PPO archives in isolated processes.
use super::*;
use safetensors::SafeTensors;
use std::env;
use std::process::Command;
use tnsr::training::checkpoint::CheckpointWriter;

// Legacy output exists only to supply migration tests with fresh input.
fn legacy_checkpoint(model: &Model, trainer: &Trainer, path: &Path) -> Result<()> {
    let (optimizer, state) = trainer.optimizer_snapshot(model)?;
    model
        .parameters
        .save(path, serde_json::to_value(&model.config)?)?;
    optimizer.save(path.join("optimizer"), serde_json::to_value(state)?)?;
    fs::write(path.join("checkpoint.sha256"), checksum(path)?)?;
    Ok(())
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
            let bundle = trainer.snapshot(model)?;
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
    assert!(Trainer::restore(original.clone(), "cpu", Some(&changed)).is_err());
    assert!(Trainer::restore(original.clone(), "cuda", Some(settings)).is_err());
    let mut invalid = original.clone();
    invalid.state.as_mut().unwrap()["schedule_update"] = json!(settings.scheduler_updates + 1);
    assert!(Trainer::restore(invalid, "cpu", Some(settings)).is_err());
    let mut invalid = original.clone();
    invalid
        .model
        .layout
        .aliases
        .insert("extra".into(), "bid_head.bias".into());
    assert!(Trainer::restore(invalid, "cpu", Some(settings)).is_err());
    let mut invalid = original;
    invalid
        .optimizer
        .as_mut()
        .unwrap()
        .layout
        .groups
        .insert("first.bid_head.bias".into(), "value".into());
    assert!(Trainer::restore(invalid, "cpu", Some(settings)).is_err());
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
            "legacy" => Trainer::resume(&root.join("old"), "cpu", Some(&settings))?,
            "converted" => Trainer::resume(&root.join("imported"), "cpu", Some(&settings))?,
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
        let weights = root.join("weights");
        let converted = import_ppo(&source)?.publish_with_identity(&weights)?;
        let tracked = source.parent().unwrap().join("safetensors").join(name);
        assert_eq!(converted, Bundle::open_with_identity(&tracked)?.1);
        assert!(Trainer::resume(&weights, "cpu", None).is_err());
        let model = Model::load(&weights)?;
        let mut trainer = Trainer::new(&settings, "cpu".into())?;
        for _ in 0..2 {
            trainer.step(&model, &batch, &settings, false)?;
        }
        trainer.advance_schedule(1)?;
        legacy_checkpoint(&model, &trainer, &root.join("old"))?;
        import_ppo(&root.join("old"))?.publish(&root.join("imported"))?;
        let reference = root.join("uninterrupted");
        let result = record(&reference, &model, &mut trainer, &batch, &settings)?;
        let count = model.parameters.iter().count();
        reject_incompatible(&reference.join("two"), &settings)?;
        assert_eq!(
            fs::read(root.join("imported/checkpoint.sha256"))?,
            fs::read(reference.join("two/checkpoint.sha256"))?
        );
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
        assert!(Trainer::resume(&root.join("old"), "cpu", Some(&settings)).is_err());
    }
    Ok(())
}
