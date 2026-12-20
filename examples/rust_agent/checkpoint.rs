//! Publish model, Adam moments and the next row together at an update boundary.
use super::State;
use anyhow::{Context, Result, ensure};
use serde_json::{json, to_value};
use std::{collections::HashMap, fs, path::Path};
use tnsr::{
    parameters::NamedParameters,
    ptx::resident::{AdamMoments, ResidentAdam},
};
use tnsr_lm::Decoder as RotaryDecoder;

pub fn save(root: &Path, state: &State, model: &RotaryDecoder, adam: &ResidentAdam) -> Result<()> {
    let dest = root.join(format!("step-{}", state.step));
    ensure!(!dest.try_exists()?, "checkpoint already exists");
    let temp = root.join(format!(".step-{}-{}.tmp", state.step, std::process::id()));
    fs::create_dir(&temp)?;
    model
        .parameters()
        .save(temp.join("model"), to_value(model.config())?)?;
    let mut moments = adam.moments()?;
    let mut archive = NamedParameters::default();
    for (name, p) in model.parameters().iter() {
        let m = moments
            .remove(&p.parameter.id())
            .context("missing Adam state")?;
        for (key, values) in [("first", m.first), ("second", m.second)] {
            archive.insert(
                format!("{key}.{name}"),
                values,
                p.parameter.shape().clone(),
                p.group.clone(),
            )?;
        }
    }
    archive.save(temp.join("optimizer"), json!({"step":state.step}))?;
    fs::write(temp.join("state.json"), serde_json::to_vec_pretty(state)?)?;
    fs::rename(&temp, &dest)?;
    Ok(())
}

pub fn restore(
    path: &Path,
    step: usize,
    model: &RotaryDecoder,
    adam: &mut ResidentAdam,
) -> Result<()> {
    let (archive, config) = NamedParameters::load(path.join("optimizer"))?;
    ensure!(
        config == json!({"step":step})
            && archive.iter().count() == 2 * model.parameters().iter().count(),
        "incompatible optimizer archive"
    );
    let mut moments = HashMap::new();
    for (name, p) in model.parameters().iter() {
        let values = |key| {
            archive
                .get(&format!("{key}.{name}"), p.parameter.shape())?
                .values()
        };
        moments.insert(
            p.parameter.id(),
            AdamMoments {
                first: values("first")?,
                second: values("second")?,
            },
        );
    }
    adam.restore_moments(step, &moments)
}
