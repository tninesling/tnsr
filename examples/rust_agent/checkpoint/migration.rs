use super::*;
use std::{env, fs, process::Command};
use tnsr::{nn::RotaryDecoderConfig, training::AdamGroup};
use tnsr_io::{Dtype, TensorView};
use tnsr_training::resident::AdamUpdate;

fn fixture(packed: bool, hybrid: bool) -> Result<(State, RotaryDecoder, Moments)> {
    let model = RotaryDecoder::new(
        RotaryDecoderConfig {
            vocab: 43,
            width: 6,
            heads: 1,
            hidden: 43,
            max_sequence: 64,
            layers: 1,
            ..RotaryDecoderConfig::RUST_126M
        },
        7,
    )?;
    let mut optimizer = json!({
        "name":"AdamW", "beta1":0.9, "beta2":0.95, "epsilon":1e-8, "clip":1.0,
        "groups":{"matrix":0.1,"vector":0.0}, "microbatch_rows": 2,
    });
    if packed {
        optimizer["moments"] = json!(PACKING);
    }
    if hybrid {
        optimizer["name"] = json!("Muon");
        optimizer["muon"] = to_value(MuonConfig::default())?;
        optimizer["muon"]["variant"] = json!("nesterov_quintic_v1");
        optimizer["muon"]["routing"] = json!("decoder_matrices_v1");
    }
    let state = State {
        version: 1,
        tokenizer_sha256: "a".repeat(64),
        dataset_sha256: "b".repeat(64),
        split_sha256: super::super::dataset::split_hash(),
        sequence: 64,
        seed: 7,
        step: 2,
        valid_tokens: 149,
        padded_positions: 107,
        next_row: 4,
        rows_per_update: 2,
        training_seconds: Some(12.456789123456789),
        schedule: json!({"name":"cosine", "peak":0.001_f32, "total":1024,"warmup":11,"floor_ratio":0.1}),
        optimizer,
    };
    let (_, ids) = policy(&state, &model)?;
    let values = model.parameters().iter().map(|(_, p)| {
        let id = p.parameter.id();
        let n = p.parameter.shape().iter().product::<usize>();
        let first: Vec<_> = (0..n)
            .map(|i| if i < 256 { (i % 17) as f32 - 7. } else { 0. })
            .collect();
        let second = if ids.contains(&id) {
            vec![]
        } else {
            first.iter().map(|x| x * x).collect()
        };
        (id, AdamMoments { first, second })
    });
    let moments = if packed {
        Moments::Packed(
            values
                .map(|(id, m)| Ok((id, QuantizedMoments::encode(&m)?)))
                .collect::<Result<_>>()?,
        )
    } else {
        Moments::Dense(values.collect())
    };
    Ok((state, model, moments))
}

fn write_legacy(path: &Path, packed: bool, hybrid: bool) -> Result<()> {
    let (state, model, moments) = fixture(packed, hybrid)?;
    let (_, ids) = policy(&state, &model)?;
    let is_muon = |id| ids.contains(&id);
    let archive = match moments {
        Moments::Packed(m) => packed::encode(&model, m, is_muon)?,
        Moments::Dense(m) => encode(&model, m, is_muon)?,
    };
    model
        .parameters()
        .save(path.join("model"), to_value(model.config())?)?;
    archive.save(path.join("optimizer"), archive_config(state.step, packed))?;
    fs::write(path.join("state.json"), serde_json::to_vec(&state)?)?;
    Ok(())
}

// CPU reference for the packed optimizer update on a fixed gradient.
// CUDA forward/backward parity is separately checked by qualify.py.
fn step_three((mut state, model, moments): (State, RotaryDecoder, Moments)) -> Result<Bundle> {
    let Moments::Packed(mut moments) = moments else {
        anyhow::bail!("expected packed optimizer")
    };
    let count = model.config().parameter_count()?;
    let update = AdamUpdate::new(state.step, count as f32 * 0.25, 1.)?;
    state.valid_tokens += 84;
    let rate = TokenCosineSchedule::new(
        serde_json::from_value(state.schedule["peak"].clone())?,
        serde_json::from_value(state.schedule["total"].clone())?,
    )?
    .rate(state.valid_tokens)?;
    for (_, p) in model.parameters().iter() {
        let shape = p.parameter.shape();
        let mut weights = p.parameter.values()?;
        let gradients = vec![0.5; weights.len()];
        let group = AdamGroup {
            beta2: 0.95,
            weight_decay: if shape.len() == 2 { 0.1 } else { 0. },
            ..AdamGroup::new(rate)
        };
        let m = moments
            .get_mut(&p.parameter.id())
            .context("missing moment")?;
        if m.second().is_some() {
            m.adamw_step(&mut weights, &gradients, &group, &update)?;
        } else {
            m.muon_step(
                shape.as_slice().try_into()?,
                &mut weights,
                &gradients,
                &group,
                update.gradient_scale,
                serde_json::from_value(state.optimizer["muon"].clone())?,
            )?;
        }
        p.parameter.set_values(weights)?;
    }
    state.step = update.timestep;
    state.next_row += state.rows_per_update;
    state.padded_positions += 44;
    bundle(&state, &model, Moments::Packed(moments))
}

#[test]
fn legacy_import_preserves_dense_and_packed_generations() -> Result<()> {
    for packed in [false, true] {
        for hybrid in [false, true] {
            let temp = tempfile::tempdir()?;
            let old = temp.path().join("old");
            write_legacy(&old, packed, hybrid)?;
            let new = temp.path().join("new");
            import_lm(&old)?.publish(&new)?;
            let (state, model, moments) = fixture(packed, hybrid)?;
            let original = bundle(&state, &model, moments)?
                .publish_with_identity(&temp.path().join("original"))?;
            let restored = import_lm(&new)?.publish_with_identity(&temp.path().join("restored"))?;
            assert_eq!(original, restored);
            fs::write(old.join("checkpoint.json"), b"{}")?;
            assert!(import_lm(&old).is_err());
        }
    }
    Ok(())
}

#[test]
fn packed_cold_restart_replays_next_update() -> Result<()> {
    if let Some(path) = env::var_os("TNSR_LM_RESTART_FIXTURE") {
        let path = Path::new(&path);
        return step_three(resume(path)?)?.publish(&path.with_extension("next"));
    }
    for hybrid in [false, true] {
        let temp = tempfile::tempdir()?;
        let old = temp.path().join("old");
        write_legacy(&old, true, hybrid)?;
        let new = temp.path().join("new");
        import_lm(&old)?.publish(&new)?;
        let reference = step_three(fixture(true, hybrid)?)?
            .publish_with_identity(&temp.path().join("reference"))?;
        for path in [old, new] {
            let child = Command::new(env::current_exe()?)
                .args([
                    "--exact",
                    "checkpoint::migration::packed_cold_restart_replays_next_update",
                ])
                .env("TNSR_LM_RESTART_FIXTURE", &path)
                .output()?;
            ensure!(
                child.status.success(),
                "child failed: {} {}",
                String::from_utf8_lossy(&child.stdout),
                String::from_utf8_lossy(&child.stderr)
            );
            let (_, actual) = Bundle::open_with_identity(&path.with_extension("next"))?;
            assert_eq!(reference, actual);
        }
    }
    Ok(())
}

#[test]
fn rejects_invalid_packing_even_with_fresh_checksums() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let (state, model, moments) = fixture(true, true)?;
    let saved = bundle(&state, &model, moments)?;
    for fault in [
        "padding", "reserved", "zero", "group", "dtype", "shape", "cursor", "routing",
    ] {
        let mut invalid = saved.clone();
        let archive = invalid.optimizer.as_mut().unwrap();
        let name = "first.words.token.weight";
        let view = &archive.tensors[name];
        assert_eq!(view.dtype(), Dtype::U32);
        assert_eq!(view.shape(), &[65]);
        let mut words = view.to_u32()?;
        match fault {
            "padding" | "reserved" | "zero" => {
                match fault {
                    "padding" => words[64] |= 1 << 16,
                    "zero" => words[64] |= 1,
                    _ => words[0] = 128,
                }
                archive
                    .tensors
                    .insert(name.into(), TensorView::from_u32(vec![65], &words)?);
            }
            "group" => {
                archive.layout.groups.insert(name.into(), "other".into());
            }
            "dtype" => {
                archive
                    .tensors
                    .insert(name.into(), TensorView::from_f32(vec![65], &[0.; 65])?);
            }
            "shape" => {
                archive
                    .tensors
                    .insert(name.into(), TensorView::from_u32(vec![1, 65], &words)?);
            }
            "cursor" => invalid.state.as_mut().unwrap()["next_row"] = json!(3),
            _ => invalid.state.as_mut().unwrap()["optimizer"]["muon"]["routing"] = json!("unknown"),
        }
        let path = temp.path().join(fault);
        invalid.publish(&path)?;
        assert!(resume(&path).is_err(), "accepted {fault}");
    }
    Ok(())
}
