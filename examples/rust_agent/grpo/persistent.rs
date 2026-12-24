//! Move Adam state across freshly sampled GRPO batches. Only durable model
//! tensor names enter the checkpoint. Process-local IDs change on every load.
use super::{Options, State, dataset};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path};
use tnsr::{parameters::NamedParameters, tensor::Parameter};
use tnsr_lm::Decoder as RotaryDecoder;

#[derive(Default)]
pub(super) struct Resume<'a> {
    pub step: usize,
    pub moments: Vec<(&'a Parameter<f32>, Vec<f32>, Vec<f32>)>,
}

fn checksums(path: &Path) -> Result<Value> {
    let mut files = serde_json::Map::new();
    for file in [
        "state.json",
        "model/manifest.json",
        "model/weights.f32",
        "optimizer/manifest.json",
        "optimizer/weights.f32",
    ] {
        files.insert(file.into(), dataset::sha256(&path.join(file))?.into());
    }
    Ok(Value::Object(files))
}

/// Return the verified file set. A worker also compares this against
/// the exact set it published, even if the coordinator renamed the round.
pub(super) fn verify(path: &Path) -> Result<Value> {
    let saved: Value =
        serde_json::from_slice(&fs::read(path.join("grpo.json")).context("read GRPO checksums")?)?;
    ensure!(
        saved == checksums(path)?,
        "GRPO checkpoint checksum mismatch"
    );
    Ok(saved)
}

pub(super) fn settings(cuda: bool, persistent: bool) -> Value {
    let mut metadata =
        json!({"name":"Adam","gradient_clip":1.0,"cuda":cuda,"model_only":!persistent});
    if persistent {
        metadata["grpo_version"] = json!(1);
    }
    metadata
}

pub(super) fn resume<'a>(
    model: &'a RotaryDecoder,
    parent: &State,
    args: &Options,
    cuda: bool,
) -> Result<Resume<'a>> {
    if !args.persistent {
        return Ok(Resume::default());
    }
    let path = &args.checkpoint;
    let marker = path.join("grpo.json");
    if parent.schedule["name"] != "grpo" {
        // The supervised optimizer (even when present) never initializes GRPO.
        ensure!(
            !marker.try_exists()? && parent.optimizer.get("grpo_version").is_none(),
            "inconsistent GRPO checkpoint metadata"
        );
        return Ok(Resume::default());
    }
    ensure!(
        parent.optimizer == settings(cuda, true),
        "GRPO resume requires persistent Adam state from the same backend"
    );
    verify(path)?;
    for (name, expected) in [("lr", args.lr), ("clip", args.clip), ("beta", args.beta)] {
        // The session settings use f32 precision even when encoded as JSON doubles.
        ensure!(
            serde_json::from_value::<f32>(parent.schedule[name].clone())? == expected,
            "GRPO {name} changed during resume"
        );
    }
    let (archive, config) = NamedParameters::load(path.join("optimizer"))?;
    ensure!(
        config == json!({"step":parent.step})
            && archive.iter().count() == 2 * model.parameters().iter().count(),
        "incompatible GRPO optimizer archive"
    );
    let mut moments = Vec::new();
    for (name, entry) in model.parameters().iter() {
        let p = &entry.parameter;
        let values = |key| archive.get(&format!("{key}.{name}"), p.shape())?.values();
        moments.push((p, values("first")?, values("second")?));
    }
    Ok(Resume {
        step: parent.step,
        moments,
    })
}

pub(super) fn snapshot(
    model: &RotaryDecoder,
    mut read: impl FnMut(usize) -> Result<(Vec<f32>, Vec<f32>)>,
) -> Result<NamedParameters> {
    let mut archive = NamedParameters::default();
    for (name, entry) in model.parameters().iter() {
        let (first, second) = read(entry.parameter.id())?;
        ensure!(
            second.iter().all(|&v| v >= 0.),
            "negative Adam variance for {name}"
        );
        for (key, values) in [("first", first), ("second", second)] {
            archive.insert(
                format!("{key}.{name}"),
                values,
                entry.parameter.shape().clone(),
                entry.group.clone(),
            )?;
        }
    }
    Ok(archive)
}

pub(super) fn publish(
    path: &Path,
    model: &RotaryDecoder,
    state: &State,
    moments: Option<NamedParameters>,
) -> Result<Option<Value>> {
    let tmp = path.with_extension(format!(
        "tmp-{}-{}",
        std::process::id(),
        rand::random::<u64>()
    ));
    fs::create_dir(&tmp)?;
    let result = (|| {
        model
            .parameters()
            .save(tmp.join("model"), serde_json::to_value(model.config())?)?;
        fs::write(tmp.join("state.json"), serde_json::to_vec_pretty(state)?)?;
        let mut published = None;
        if let Some(archive) = moments {
            archive.save(tmp.join("optimizer"), json!({"step": state.step}))?;
            let identity = checksums(&tmp)?;
            fs::write(tmp.join("grpo.json"), serde_json::to_vec_pretty(&identity)?)?;
            published = Some(identity);
        }
        ensure!(!path.try_exists()?, "output already exists");
        fs::rename(&tmp, path)?;
        Ok(published)
    })();
    if result.is_err() {
        // This process created the unique staging directory above.
        let _ = fs::remove_dir_all(&tmp);
    }
    result
}
