//! Move Adam state across freshly sampled GRPO batches. Only durable model
//! tensor names enter the checkpoint. Process-local IDs change on every load.
use super::{Options, State, dataset};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path};
use tnsr::{parameters::NamedParameters, tensor::Parameter};
use tnsr_io::{Bundle, Identity, Snapshot, TensorView};
use tnsr_lm::Decoder as RotaryDecoder;

type Moment<'a> = (&'a Parameter<f32>, Vec<f32>, Vec<f32>);

#[derive(Default)]
pub(super) struct Resume<'a> {
    pub step: usize,
    pub moments: Vec<Moment<'a>>,
}

pub(super) fn checksums(path: &Path) -> Result<Value> {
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

fn verify_legacy(path: &Path) -> Result<Value> {
    let saved: Value =
        serde_json::from_slice(&fs::read(path.join("grpo.json")).context("read GRPO checksums")?)?;
    // The legacy checksum covers fixed paths. Never follow a manifest to
    // another file whose contents were not part of that checksum.
    for name in ["model/manifest.json", "optimizer/manifest.json"] {
        let manifest: Value = serde_json::from_slice(&fs::read(path.join(name))?)?;
        ensure!(
            manifest["data_file"] == "weights.f32",
            "unverified GRPO data path"
        );
    }
    ensure!(
        saved == checksums(path)?,
        "GRPO checkpoint checksum mismatch"
    );
    Ok(saved)
}

/// The worker accepts a renamed generation, never a different valid parent.
pub(super) fn verify(path: &Path) -> Result<Identity> {
    let (_, identity) = Bundle::open_with_identity(path)?;
    Ok(identity)
}

pub(super) struct Parent {
    pub state: State,
    pub model: RotaryDecoder,
    pub optimizer: Option<Snapshot>,
    pub model_hash: String,
}

/// Read the verified state and optimizer together, before the first update.
pub(super) fn read_parent(path: &Path) -> Result<Parent> {
    let (state, model, optimizer, model_hash) = if tnsr_io::is_bundle(path)? {
        let (bundle, id) = Bundle::open_with_identity(path)?;
        let (state, model) = super::super::load_bundle(&bundle)?;
        let optimizer = if bundle.application == "rust-grpo" {
            bundle.optimizer
        } else {
            None
        };
        (state, model, optimizer, id.model_sha256)
    } else {
        let persistent = path.join("grpo.json").try_exists()?;
        let before = persistent.then(|| verify_legacy(path)).transpose()?;
        let (state, model) = super::super::load_legacy(path)?;
        let (optimizer, hash) = if let Some(checksums) = before {
            ensure!(
                state.schedule["name"] == "grpo",
                "inconsistent GRPO checkpoint metadata"
            );
            let (archive, config) = NamedParameters::load(path.join("optimizer"))?;
            ensure!(
                config == json!({"step":state.step}),
                "GRPO optimizer step mismatch"
            );
            ensure!(
                verify_legacy(path)? == checksums,
                "GRPO checkpoint changed during read"
            );
            let hash = checksums["model/weights.f32"]
                .as_str()
                .context("missing GRPO policy digest")?;
            (Some(Snapshot::capture(&archive)?), hash.to_owned())
        } else {
            ensure!(
                state.schedule["name"] != "grpo" || !path.join("optimizer").try_exists()?,
                "missing GRPO checksums"
            );
            (None, dataset::sha256(&path.join("model/weights.f32"))?)
        };
        (state, model, optimizer, hash)
    };
    if state.schedule["name"] == "grpo" {
        let cuda = state.optimizer["cuda"]
            .as_bool()
            .context("missing GRPO backend")?;
        ensure!(
            state.optimizer == settings(cuda, optimizer.is_some()),
            "inconsistent GRPO optimizer metadata"
        );
        let schedule = &state.schedule;
        let lr: f32 = serde_json::from_value(schedule["lr"].clone())?;
        let clip: f32 = serde_json::from_value(schedule["clip"].clone())?;
        let beta: f32 = serde_json::from_value(schedule["beta"].clone())?;
        ensure!(
            lr.is_finite()
                && lr > 0.
                && clip > 0.
                && clip < 1.
                && beta.is_finite()
                && beta >= 0.
                && schedule["parent_step"].as_u64().is_some_and(|n| n > 0)
                && schedule["parent_weights_sha256"].as_str().is_some_and(
                    |hash| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())
                )
                && i32::try_from(state.step).is_ok(),
            "invalid GRPO schedule"
        );
    } else {
        ensure!(
            state.optimizer.get("grpo_version").is_none(),
            "inconsistent GRPO checkpoint metadata"
        );
    }
    Ok(Parent {
        state,
        model,
        optimizer,
        model_hash,
    })
}

/// Convert only a legacy GRPO generation. Supervised Adam state cannot initialize GRPO.
pub fn import_grpo(path: &Path) -> Result<Bundle> {
    ensure!(
        !tnsr_io::is_bundle(path)?,
        "expected legacy GRPO checkpoint"
    );
    let parent = read_parent(path)?;
    ensure!(
        parent.state.schedule["name"] == "grpo",
        "not a GRPO checkpoint"
    );
    if let Some(archive) = &parent.optimizer {
        moments(&parent.model, archive)?;
    }
    bundle(&parent.model, &parent.state, parent.optimizer)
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
    optimizer: Option<Snapshot>,
) -> Result<Resume<'a>> {
    if !args.persistent || parent.schedule["name"] != "grpo" {
        return Ok(Resume::default());
    }
    ensure!(
        parent.optimizer == settings(cuda, true),
        "GRPO resume requires persistent Adam state from the same backend"
    );
    for (name, expected) in [("lr", args.lr), ("clip", args.clip), ("beta", args.beta)] {
        // The session settings use f32 precision even when encoded as JSON doubles.
        ensure!(
            serde_json::from_value::<f32>(parent.schedule[name].clone())? == expected,
            "GRPO {name} changed during resume"
        );
    }
    let archive = optimizer.context("missing persistent GRPO optimizer")?;
    Ok(Resume {
        step: parent.step,
        moments: moments(model, &archive)?,
    })
}

fn moments<'a>(model: &'a RotaryDecoder, archive: &Snapshot) -> Result<Vec<Moment<'a>>> {
    ensure!(
        archive.layout.aliases.is_empty()
            && archive.tensors.len() == 2 * model.parameters().iter().count(),
        "incompatible GRPO optimizer archive"
    );
    let mut moments = Vec::new();
    for (name, entry) in model.parameters().iter() {
        let p = &entry.parameter;
        let values = |key| -> Result<Vec<f32>> {
            let key = format!("{key}.{name}");
            let view = archive
                .tensors
                .get(&key)
                .with_context(|| format!("missing {key}"))?;
            ensure!(
                view.shape() == p.shape() && archive.layout.groups.get(&key) == Some(&entry.group),
                "invalid GRPO moment shape or group for {key}"
            );
            view.to_f32()
        };
        let second = values("second")?;
        ensure!(
            second.iter().all(|&v| v >= 0.),
            "negative Adam variance for {name}"
        );
        moments.push((p, values("first")?, second));
    }
    Ok(moments)
}

pub(super) fn snapshot(
    model: &RotaryDecoder,
    mut read: impl FnMut(usize) -> Result<(Vec<f32>, Vec<f32>)>,
) -> Result<Snapshot> {
    let mut archive = Snapshot {
        tensors: Default::default(),
        layout: Default::default(),
    };
    for (name, entry) in model.parameters().iter() {
        let (first, second) = read(entry.parameter.id())?;
        ensure!(
            second.iter().all(|&v| v >= 0.),
            "negative Adam variance for {name}"
        );
        for (key, values) in [("first", first), ("second", second)] {
            let name = format!("{key}.{name}");
            let view = TensorView::from_f32(entry.parameter.shape().clone(), &values)?;
            archive
                .layout
                .groups
                .insert(name.clone(), entry.group.clone());
            archive.tensors.insert(name, view);
        }
    }
    Ok(archive)
}

fn bundle(model: &RotaryDecoder, state: &State, optimizer: Option<Snapshot>) -> Result<Bundle> {
    Ok(Bundle {
        application: "rust-grpo".into(),
        model: Snapshot::capture(model.parameters())?,
        config: serde_json::to_value(model.config())?,
        state: Some(serde_json::to_value(state)?),
        optimizer,
    })
}

pub(super) fn publish(
    path: &Path,
    model: &RotaryDecoder,
    state: &State,
    optimizer: Option<Snapshot>,
) -> Result<Identity> {
    bundle(model, state, optimizer)?.publish_with_identity(path)
}
