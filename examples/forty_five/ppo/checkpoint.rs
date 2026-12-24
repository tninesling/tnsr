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

    pub fn checkpoint(&self, model: &Model, directory: &Path) -> Result<Value> {
        ensure!(
            !directory.try_exists()?,
            "checkpoint directory already exists"
        );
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
        let parent = directory.parent().context("missing checkpoint parent")?;
        fs::create_dir_all(parent)?;
        let staging = parent.join(format!(".ppo-{:016x}.tmp", rand::random::<u64>()));
        fs::create_dir(&staging)?;
        let publish = || -> Result<()> {
            model
                .parameters
                .save(&staging, serde_json::to_value(&model.config)?)?;
            archive.save(staging.join("optimizer"), serde_json::to_value(state)?)?;
            fs::write(staging.join("checkpoint.sha256"), checksum(&staging)?)?;
            fs::rename(&staging, directory).context("publish PPO checkpoint")
        };
        if let Err(error) = publish() {
            let _ = fs::remove_dir_all(&staging);
            return Err(error);
        }
        let mut status = self.checkpoint_status();
        status["saved"] = json!(directory);
        Ok(status)
    }

    pub fn resume(directory: &Path, backend: &str) -> Result<(Model, Self)> {
        let expected = fs::read_to_string(directory.join("checkpoint.sha256"))
            .context("resume requires a PPO checkpoint")?;
        ensure!(
            checksum(directory)? == expected,
            "PPO checkpoint checksum mismatch"
        );
        let model = Model::load(directory)?;
        let (archive, config) = NamedParameters::load(directory.join("optimizer"))?;
        let state: State = serde_json::from_value(config)?;
        ensure!(
            state.version == 1 && state.backend == backend,
            "incompatible PPO checkpoint version/backend"
        );
        ensure!(
            matches!(backend, "cpu" | "cuda") && (backend == "cpu" || cfg!(feature = "cuda")),
            "unsupported PPO checkpoint backend"
        );
        let mut trainer = Self::new(&state.settings, backend.into())?;
        let steps = state.optimizer_steps;
        ensure!(
            archive.iter().count() == 2 * model.parameters.iter().count(),
            "Adam tensor count mismatch"
        );
        let mut groups = [Vec::new(), Vec::new()];
        for (name, entry) in model.parameters.iter() {
            let values = |prefix| {
                archive
                    .get(&format!("{prefix}.{name}"), entry.parameter.shape())?
                    .values()
            };
            let group = usize::from(entry.group != "policy");
            groups[group].push((&entry.parameter, values("first")?, values("second")?));
        }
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
mod tests {
    use super::*;

    fn round_trip(backend: &str, fixture: &str) -> Result<()> {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples/forty_five/fixtures")
            .join(fixture);
        let data: Value = serde_json::from_slice(&fs::read(source.join("ppo.json"))?)?;
        let batch = serde_json::from_value(data["batch"].clone())?;
        let settings: Settings = serde_json::from_value(data["settings"].clone())?;
        let model = Model::load(&source)?;
        let mut trainer = Trainer::new(&settings, backend.into())?;
        let directory =
            std::env::temp_dir().join(format!("tnsr-ppo-{:016x}", rand::random::<u64>()));
        assert!(trainer.checkpoint(&model, &directory).is_err());
        assert!(Trainer::resume(&source, backend).is_err());
        for _ in 0..2 {
            trainer.step(&model, &batch, &settings, false)?;
        }
        trainer.advance_schedule(1)?;
        let saved = trainer.checkpoint(&model, &directory)?;
        assert_eq!(saved["optimizer_steps"], 2);
        assert_eq!(saved["schedule_update"], 1);
        assert!(trainer.checkpoint(&model, &directory).is_err());
        assert!(Trainer::resume(&directory, "invalid").is_err());
        let (new_model, mut resumed) = Trainer::resume(&directory, backend)?;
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
        let optimizer = directory.join("optimizer/weights.f32");
        let mut data = fs::read(&optimizer)?;
        data[0] ^= 1;
        fs::write(optimizer, data)?;
        let error = Trainer::resume(&directory, backend)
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
        if let Err(error) = crate::runtime("cuda") {
            if std::env::var("TNSR_REQUIRE_CUDA").as_deref() == Ok("1") {
                return Err(error);
            }
            return Ok(());
        }
        round_trip("cuda", "tiny")
    }
}
