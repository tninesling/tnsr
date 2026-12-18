use super::model;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, fs, path::Path};
use tnsr::{
    nn::Gpt,
    parameters::NamedParameters,
    ptx::resident::{AdamMoments, ResidentAdam},
};

#[derive(Serialize, Deserialize)]
pub struct State {
    pub corpus: [u64; 2],
    pub step: usize,
    pub validation: f32,
    pub batch: usize,
    pub steps: usize,
    pub lr: f32,
}

pub fn save(dir: &Path, gpt: &Gpt, adam: &ResidentAdam, state: &State) -> Result<()> {
    let temp = dir.with_extension("partial");
    fs::create_dir(&temp)?;
    let mut params = NamedParameters::default();
    let mut moments = adam.moments()?;
    for (name, p) in gpt.named_parameters() {
        let m = moments.remove(&p.id()).context("missing moments")?;
        for (key, data) in [
            ("model", p.values()?),
            ("first", m.first),
            ("second", m.second),
        ] {
            params.insert(
                format!("{key}.{name}"),
                data,
                p.shape().clone(),
                key.to_string(),
            )?;
        }
    }
    params.save(
        &temp,
        serde_json::json!({"format":"rust-infill-v1","state":state}),
    )?;
    fs::rename(temp, dir)?;
    Ok(())
}

pub fn load(path: &Path) -> Result<(Gpt, State, HashMap<usize, AdamMoments>)> {
    let (params, config) = NamedParameters::load(path)?;
    ensure!(
        config["format"] == "rust-infill-v1",
        "incompatible infill checkpoint"
    );
    let state: State = serde_json::from_value(config["state"].clone())?;
    let gpt = model();
    let named = gpt.named_parameters();
    ensure!(
        params.iter().count() == 3 * named.len(),
        "unexpected checkpoint tensor count"
    );
    let mut moments = HashMap::new();
    for (name, p) in named {
        let read = |key| params.get(&format!("{key}.{name}"), p.shape())?.values();
        p.set_values(read("model")?)?;
        moments.insert(
            p.id(),
            AdamMoments {
                first: read("first")?,
                second: read("second")?,
            },
        );
    }
    Ok((gpt, state, moments))
}
