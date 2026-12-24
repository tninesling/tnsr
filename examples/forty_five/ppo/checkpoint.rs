//! Resumable PPO snapshots at completed optimizer steps. Tensor names, never
//! process-local parameter IDs, connect the model and both Adam groups.
use super::{Model, Settings, Trainer};
use anyhow::{Context, Result, ensure};
use ring::digest::{self, SHA256};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use tnsr::parameters::{NamedParameter, NamedParameters};
use tnsr::tensor::Parameter;
use tnsr_io::{Bundle, Snapshot, is_bundle};

pub const APPLICATION: &str = "forty-five-ppo";
type Moments<'a> = (&'a Parameter<f32>, Vec<f32>, Vec<f32>);

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    version: u32,
    backend: String,
    optimizer_steps: usize,
    schedule_update: Option<usize>,
    settings: Settings,
}

// Bind model, optimizer and metadata together, including their file boundaries.
fn checksum(directory: &Path) -> Result<String> {
    let mut digest = digest::Context::new(&SHA256);
    let mut buffer = vec![0; 65536];
    for file in [
        "manifest.json",
        "weights.f32",
        "optimizer/manifest.json",
        "optimizer/weights.f32",
    ] {
        let mut reader =
            File::open(directory.join(file)).with_context(|| format!("open {file}"))?;
        digest.update(&reader.metadata()?.len().to_le_bytes());
        loop {
            let count = reader.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            digest.update(&buffer[..count]);
        }
    }
    Ok(digest
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Import an existing PPO archive without creating a CUDA context or taking
/// a step. A partial checkpoint cannot become a weights-only initialization.
pub fn import_ppo(directory: &Path) -> Result<Bundle> {
    ensure!(!is_bundle(directory)?, "expected legacy PPO archive");
    let training = fs::read_dir(directory)?.try_fold(false, |found, entry| {
        let name = entry?.file_name();
        std::io::Result::Ok(found || name == "optimizer" || name == "checkpoint.sha256")
    })?;
    if training {
        let expected = fs::read_to_string(directory.join("checkpoint.sha256"))
            .context("missing PPO checkpoint checksum")?;
        ensure!(
            checksum(directory)? == expected,
            "PPO checkpoint checksum mismatch"
        );
        // The checksum binds these two fixed payload paths.
        for file in ["manifest.json", "optimizer/manifest.json"] {
            let manifest: Value = serde_json::from_slice(&fs::read(directory.join(file))?)?;
            ensure!(
                manifest["data_file"] == "weights.f32",
                "unverified PPO data path"
            );
        }
    }
    let (parameters, config) = NamedParameters::load(directory)?;
    let mut bundle = Bundle {
        application: APPLICATION.into(),
        model: Snapshot::capture(&parameters)?,
        config,
        optimizer: None,
        state: None,
    };
    let model = Model::from_bundle(&bundle)?;
    if training {
        let (archive, state) = NamedParameters::load(directory.join("optimizer"))?;
        bundle.optimizer = Some(Snapshot::capture(&archive)?);
        bundle.state = Some(state);
        prepare(&model, &bundle, None)?;
    }
    Ok(bundle)
}

pub(in super::super) fn read(directory: &Path) -> Result<Bundle> {
    if is_bundle(directory)? {
        Bundle::open(directory)
    } else {
        import_ppo(directory)
    }
}

/// Validate both Adam groups and the complete application state on the host.
/// Conversion of CUDA runs needs no live GPU or change of backend.
fn prepare<'a>(
    model: &'a Model,
    bundle: &Bundle,
    expected: Option<&Settings>,
) -> Result<(State, [Vec<Moments<'a>>; 2])> {
    let raw = bundle.state.as_ref().context("missing PPO state")?;
    let state: State = serde_json::from_value(raw.clone())?;
    ensure!(
        state.version == 1 && matches!(state.backend.as_str(), "cpu" | "cuda"),
        "incompatible PPO version/backend"
    );
    // Settings accepts defaults for worker requests. A native resume must not
    // silently default an omitted learning rate or any other training setting.
    ensure!(
        raw.get("schedule_update").is_some()
            && raw["settings"] == serde_json::to_value(&state.settings)?
            && state
                .schedule_update
                .is_none_or(|update| update <= state.settings.scheduler_updates),
        "incomplete or invalid PPO settings/schedule"
    );
    if let Some(expected) = expected {
        ensure!(
            raw["settings"] == serde_json::to_value(expected)?,
            "PPO settings mismatch"
        );
    }
    Trainer::new(&state.settings, state.backend.clone())?;
    ensure!(
        state.optimizer_steps > 0 && i32::try_from(state.optimizer_steps).is_ok(),
        "invalid PPO timestep"
    );
    let archive = bundle.optimizer.as_ref().context("missing Adam moments")?;
    ensure!(
        archive.layout.aliases.is_empty()
            && archive.tensors.len() == 2 * model.parameters.iter().count(),
        "unexpected tied or missing Adam tensors"
    );
    let mut groups = [Vec::new(), Vec::new()];
    for (name, entry) in model.parameters.iter() {
        let values = |prefix| {
            let key = format!("{prefix}.{name}");
            ensure!(
                archive.layout.groups.get(&key) == Some(&entry.group),
                "missing or misgrouped Adam tensor {key}"
            );
            let tensor = archive
                .tensors
                .get(&key)
                .with_context(|| format!("missing {key}"))?;
            ensure!(
                tensor.shape() == entry.parameter.shape(),
                "wrong shape for {key}"
            );
            tensor.to_f32()
        };
        let group = usize::from(entry.group != "policy");
        let variance = values("second")?;
        ensure!(
            variance.iter().all(|&x| x >= 0.),
            "negative Adam variance for {name}"
        );
        groups[group].push((&entry.parameter, values("first")?, variance));
    }
    Ok((state, groups))
}

impl Trainer {
    pub fn checkpoint_status(&self) -> Value {
        json!({
            "optimizer_steps": self.steps,
            "schedule_update": self.schedule_update.unwrap_or_default(),
            "settings": self.initial,
        })
    }

    fn visit_moments(
        &self,
        model: &Model,
        mut visit: impl FnMut(&str, &NamedParameter, &[f32], &[f32]) -> Result<()>,
    ) -> Result<()> {
        ensure!(self.steps > 0, "checkpoint requires a successful Adam step");
        #[cfg(feature = "cuda")]
        if let Some(owner) = &self.resident {
            let moments = owner.moments()?;
            for (name, entry) in model.parameters.iter() {
                let state = moments
                    .get(&entry.parameter.id())
                    .context("missing resident Adam state")?;
                visit(name, entry, &state.first, &state.second)?;
            }
            return Ok(());
        }
        ensure!(
            self.policy.timestep() == self.steps && self.value.timestep() == self.steps,
            "Adam step mismatch"
        );
        for (name, entry) in model.parameters.iter() {
            let adam = if entry.group == "policy" {
                &self.policy
            } else {
                &self.value
            };
            let (m, v) = adam
                .moments(entry.parameter.id())
                .context("missing CPU Adam state")?;
            visit(name, entry, m, v)?;
        }
        Ok(())
    }

    /// Explicit diagnostic download, excluded from update timing.
    pub fn optimizer_state(&self, model: &Model) -> Result<Value> {
        let mut moments = serde_json::Map::new();
        self.visit_moments(model, |name, _, first, second| {
            moments.insert(name.into(), json!({"first":first, "second":second}));
            Ok(())
        })?;
        Ok(json!({"step":self.steps, "moments":moments}))
    }

    fn optimizer_snapshot(&self, model: &Model) -> Result<(NamedParameters, State)> {
        let mut archive = NamedParameters::default();
        self.visit_moments(model, |name, entry, first, second| {
            ensure!(
                second.iter().all(|&v| v >= 0.),
                "negative Adam variance for {name}"
            );
            for (prefix, values) in [("first", first), ("second", second)] {
                archive.insert(
                    format!("{prefix}.{name}"),
                    values.to_vec(),
                    entry.parameter.shape().clone(),
                    entry.group.clone(),
                )?;
            }
            Ok(())
        })?;
        let state = State {
            version: 1,
            backend: self.backend.clone(),
            optimizer_steps: self.steps,
            schedule_update: self.schedule_update,
            settings: self.initial.clone(),
        };
        Ok((archive, state))
    }

    fn snapshot(&self, model: &Model) -> Result<Bundle> {
        let (optimizer, state) = self.optimizer_snapshot(model)?;
        Ok(Bundle {
            optimizer: Some(Snapshot::capture(&optimizer)?),
            state: Some(serde_json::to_value(state)?),
            ..model.weights()?
        })
    }

    pub fn checkpoint(&self, model: &Model, directory: &Path) -> Result<Value> {
        ensure!(
            !directory.try_exists()?,
            "checkpoint directory already exists"
        );
        self.snapshot(model)?.publish(directory)?;
        let mut status = self.checkpoint_status();
        status["saved"] = json!(directory);
        Ok(status)
    }

    pub fn resume(
        directory: &Path,
        backend: &str,
        expected: Option<&Settings>,
    ) -> Result<(Model, Self)> {
        let bundle = if is_bundle(directory)? {
            Bundle::resume(directory, APPLICATION)?
        } else {
            import_ppo(directory)?
        };
        Self::restore(bundle, backend, expected)
    }

    fn restore(
        bundle: Bundle,
        backend: &str,
        expected: Option<&Settings>,
    ) -> Result<(Model, Self)> {
        let model = Model::from_bundle(&bundle)?;
        let (state, groups) = prepare(&model, &bundle, expected)?;
        ensure!(
            state.backend == backend && (backend == "cpu" || cfg!(feature = "cuda")),
            "incompatible PPO checkpoint backend"
        );
        let mut trainer = Self::new(&state.settings, backend.into())?;
        let steps = state.optimizer_steps;
        if backend == "cpu" {
            let [policy, value] = groups;
            trainer.policy.restore_moments(steps, policy)?;
            trainer.value.restore_moments(steps, value)?;
        } else {
            #[cfg(feature = "cuda")]
            {
                use tnsr::ptx::resident::AdamMoments;
                let moments = groups
                    .into_iter()
                    .flatten()
                    .map(|(p, first, second)| (p.id(), AdamMoments { first, second }))
                    .collect();
                let mut owner = trainer.resident_optimizer(&model)?;
                owner.restore_moments(steps, &moments)?;
                trainer.resident = Some(owner);
            }
        }
        trainer.steps = steps;
        if let Some(update) = state.schedule_update {
            trainer.advance_schedule(update)?;
        }
        Ok((model, trainer))
    }
}

#[cfg(test)]
use super::Batch;

#[cfg(test)]
fn fixture(name: &str) -> Result<(std::path::PathBuf, Batch, Settings)> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples/forty_five/fixtures")
        .join(name);
    let data: Value = serde_json::from_slice(&fs::read(source.join("ppo.json"))?)?;
    Ok((
        source,
        serde_json::from_value(data["batch"].clone())?,
        serde_json::from_value(data["settings"].clone())?,
    ))
}

#[cfg(test)]
mod migration;

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(backend: &str, name: &str) -> Result<()> {
        let (source, batch, settings) = fixture(name)?;
        let model = Model::load(&source)?;
        let mut trainer = Trainer::new(&settings, backend.into())?;
        let directory =
            std::env::temp_dir().join(format!("tnsr-ppo-{:016x}", rand::random::<u64>()));
        assert!(trainer.checkpoint(&model, &directory).is_err());
        assert!(Trainer::resume(&source, backend, None).is_err());
        for _ in 0..2 {
            trainer.step(&model, &batch, &settings, false)?;
        }
        trainer.advance_schedule(1)?;
        let saved = trainer.checkpoint(&model, &directory)?;
        assert_eq!(saved["optimizer_steps"], 2);
        assert_eq!(saved["schedule_update"], 1);
        assert!(trainer.checkpoint(&model, &directory).is_err());
        assert!(Trainer::resume(&directory, "invalid", None).is_err());
        let (new_model, mut resumed) = Trainer::resume(&directory, backend, Some(&settings))?;
        assert_eq!(trainer.checkpoint_status(), resumed.checkpoint_status());
        assert_eq!(
            trainer.optimizer_state(&model)?,
            resumed.optimizer_state(&new_model)?
        );
        assert!(resumed.compiled.is_empty());
        let reference = trainer.step(&model, &batch, &settings, false)?;
        let actual = resumed.step(&new_model, &batch, &settings, false)?;
        assert_eq!(actual["optimizer_steps"], 3);
        assert_eq!(reference["metrics"], actual["metrics"]);
        for (name, original) in model.parameters.iter() {
            let new = new_model.parameters.get(name, original.parameter.shape())?;
            assert_ne!(new.id(), original.parameter.id());
            let expected = original.parameter.values()?;
            for (x, y) in new.values()?.iter().zip(expected) {
                assert!((x - y).abs() <= 1e-7, "{name} {x} vs {y}");
            }
        }
        // The restored state above must be exact. After a fresh CUDA step,
        // repeated embedding IDs use atom.global.add.f32 in an unspecified
        // order. Bound only those moment differences on this tiny fixture.
        assert_eq!(trainer.steps, resumed.steps);
        let mut expected = std::collections::BTreeMap::new();
        trainer.visit_moments(&model, |name, _, m, v| {
            expected.insert(name.to_owned(), (m.to_vec(), v.to_vec()));
            Ok(())
        })?;
        resumed.visit_moments(&new_model, |name, _, m, v| {
            let (first, second) = expected.remove(name).context("unexpected parameter")?;
            for (kind, a, b, limit) in [("first", first, m, 1e-9), ("second", second, v, 1e-14)] {
                if backend == "cuda" && name.ends_with("_embedding.weight") {
                    assert_eq!(a.len(), b.len());
                    for (i, (x, y)) in a.iter().zip(b).enumerate() {
                        assert!((x - y).abs() <= limit, "{name} {kind}[{i}] {x} vs {y}");
                    }
                } else {
                    assert_eq!(a, b, "{name} {kind}");
                }
            }
            Ok(())
        })?;
        assert!(expected.is_empty());
        assert_eq!(trainer.advance_schedule(2)?, resumed.advance_schedule(2)?);
        let optimizer = directory.join("optimizer.safetensors");
        let mut data = fs::read(&optimizer)?;
        data[0] ^= 1;
        fs::write(optimizer, data)?;
        let error = Trainer::resume(&directory, backend, Some(&settings))
            .err()
            .context("accepted corrupt checkpoint")?;
        assert!(error.to_string().contains("checksum"));
        fs::remove_dir_all(directory)?;
        Ok(())
    }

    #[test]
    fn cold_restart_restores_both_adam_groups_and_schedule() -> Result<()> {
        round_trip("cpu", "tiny")?;
        round_trip("cpu", "tiny-separate")
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn resident_restart_restores_both_adam_groups_and_schedule() -> Result<()> {
        if let Err(error) = super::super::super::runtime("cuda") {
            if std::env::var("TNSR_REQUIRE_CUDA").as_deref() == Ok("1") {
                return Err(error);
            }
            return Ok(());
        }
        round_trip("cuda", "tiny")
    }
}
