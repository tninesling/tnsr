//! Infill checkpoints keep the original Adam groups and corpus cursor.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::HashMap, path::Path};
use tnsr::{
    nn::{Gpt, GptConfig},
    parameters::NamedParameters,
    training::AdamMoments,
};
use tnsr_io::{Bundle, Snapshot};

pub const LEN: usize = 256;
pub const VOCAB: usize = 260;
const APPLICATION: &str = "gpt-infill";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub corpus: [u64; 2],
    pub step: usize,
    pub validation: f32,
    pub batch: usize,
    pub steps: usize,
    pub lr: f32,
}

pub fn model() -> Gpt {
    Gpt::new(GptConfig {
        vocab_size: VOCAB,
        max_sequence_length: LEN,
        embed_dim: 512,
        num_heads: 8,
        feed_forward_dim: 2048,
        num_layers: 8,
        layer_norm_epsilon: 1e-5,
    })
}

fn config(gpt: &Gpt) -> serde_json::Value {
    let c = gpt.config();
    json!({"format":"rust-infill-v1","vocab":c.vocab_size,"context":c.max_sequence_length,
    "width":c.embed_dim,"heads":c.num_heads,"hidden":c.feed_forward_dim,"layers":c.num_layers,
    "epsilon":c.layer_norm_epsilon})
}

fn capture(gpt: &Gpt, mut moments: HashMap<usize, AdamMoments>, state: &State) -> Result<Bundle> {
    let mut model = NamedParameters::default();
    let mut optimizer = NamedParameters::default();
    for (name, p) in gpt.named_parameters() {
        let m = moments.remove(&p.id()).context("missing moments")?;
        ensure!(
            m.second.iter().all(|x| *x >= 0.),
            "negative variance for {name}"
        );
        model.insert(name.clone(), p.values()?, p.shape().clone(), "model".into())?;
        for (key, data) in [("first", m.first), ("second", m.second)] {
            optimizer.insert(format!("{key}.{name}"), data, p.shape().clone(), key.into())?;
        }
    }
    ensure!(moments.is_empty(), "unexpected moments");
    Ok(Bundle {
        application: APPLICATION.into(),
        model: Snapshot::capture(&model)?,
        optimizer: Some(Snapshot::capture(&optimizer)?),
        state: Some(serde_json::to_value(state)?),
        config: config(gpt),
    })
}

#[cfg(feature = "cuda")]
pub fn save(
    dir: &Path,
    gpt: &Gpt,
    adam: &tnsr::training::ResidentAdam,
    state: &State,
) -> Result<()> {
    capture(gpt, adam.moments()?, state)?.publish(dir)
}

fn split(path: &Path, gpt: &Gpt) -> Result<Bundle> {
    let (params, metadata) = NamedParameters::load(path)?;
    ensure!(
        metadata["format"] == "rust-infill-v1",
        "incompatible infill checkpoint"
    );
    let mut model = NamedParameters::default();
    let mut optimizer = NamedParameters::default();
    for (name, entry) in params.iter() {
        let (prefix, param) = name.split_once('.').context("missing infill prefix")?;
        ensure!(
            matches!(prefix, "model" | "first" | "second") && entry.group == prefix,
            "wrong group {name}"
        );
        let (out, key) = if prefix == "model" {
            (&mut model, param)
        } else {
            (&mut optimizer, name)
        };
        out.insert(
            key.into(),
            entry.parameter.values()?,
            entry.parameter.shape().clone(),
            entry.group.clone(),
        )?;
    }
    Ok(Bundle {
        application: APPLICATION.into(),
        model: Snapshot::capture(&model)?,
        config: config(gpt),
        optimizer: Some(Snapshot::capture(&optimizer)?),
        state: Some(metadata["state"].clone()),
    })
}

fn restore(bundle: &Bundle, gpt: Gpt) -> Result<(Gpt, State, HashMap<usize, AdamMoments>)> {
    ensure!(
        bundle.application == APPLICATION && bundle.config == config(&gpt),
        "incompatible GPT configuration"
    );
    let state: State =
        serde_json::from_value(bundle.state.clone().context("missing infill state")?)?;
    ensure!(
        (1..=state.steps).contains(&state.step)
            && (1..=32).contains(&state.batch)
            && state.lr.is_finite()
            && state.lr > 0.
            && state.validation.is_finite(),
        "invalid infill state"
    );
    let optimizer = bundle
        .optimizer
        .as_ref()
        .context("missing infill optimizer")?;
    let named = gpt.named_parameters();
    ensure!(
        bundle.model.tensors.len() == named.len()
            && optimizer.tensors.len() == 2 * named.len()
            && bundle.model.layout.aliases.is_empty()
            && optimizer.layout.aliases.is_empty(),
        "unexpected infill tensors"
    );
    let mut moments = HashMap::new();
    for (name, p) in named {
        let read = |src: &Snapshot, key: &str, group: &str| -> Result<Vec<f32>> {
            let tensor = src
                .tensors
                .get(key)
                .with_context(|| format!("missing {key}"))?;
            ensure!(
                src.layout.groups.get(key).map(String::as_str) == Some(group)
                    && tensor.shape() == p.shape(),
                "wrong shape/group {key}"
            );
            tensor.to_f32()
        };
        let first = read(optimizer, &format!("first.{name}"), "first")?;
        let second = read(optimizer, &format!("second.{name}"), "second")?;
        ensure!(
            second.iter().all(|x| *x >= 0.),
            "negative variance for {name}"
        );
        p.set_values(read(&bundle.model, &name, "model")?)?;
        moments.insert(p.id(), AdamMoments { first, second });
    }
    Ok((gpt, state, moments))
}

pub fn import_infill(path: &Path) -> Result<Bundle> {
    let gpt = model();
    let bundle = split(path, &gpt)?;
    restore(&bundle, gpt)?;
    Ok(bundle)
}

#[cfg(feature = "cuda")]
pub fn load(path: &Path) -> Result<(Gpt, State, HashMap<usize, AdamMoments>)> {
    let gpt = model();
    let bundle = if tnsr_io::is_bundle(path)? {
        Bundle::resume(path, APPLICATION)?
    } else {
        split(path, &gpt)?
    };
    restore(&bundle, gpt)
}

#[cfg(test)]
#[test]
fn infill_split_preserves_state_and_moments() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let tiny = || {
        Gpt::new(GptConfig {
            vocab_size: 16,
            max_sequence_length: 8,
            embed_dim: 4,
            num_heads: 2,
            feed_forward_dim: 8,
            num_layers: 1,
            layer_norm_epsilon: 1e-5,
        })
    };
    let gpt = tiny();
    let mut params = NamedParameters::default();
    for (name, p) in gpt.named_parameters() {
        let n = p.values()?.len();
        for (k, data) in [
            ("model", p.values()?),
            ("first", vec![-0.25; n]),
            ("second", vec![0.5; n]),
        ] {
            params.insert(format!("{k}.{name}"), data, p.shape().clone(), k.into())?;
        }
    }
    params.save(tmp.path(),json!({"format":"rust-infill-v1","state":{"batch":1,"steps":4,"step":2,"validation":1.2f32,"lr":0.01f32,"corpus":[1,2]}}))?;
    let original = split(tmp.path(), &gpt)?;
    let path = tmp.path().join("new");
    original.publish(&path)?;
    let loaded = Bundle::resume(&path, APPLICATION)?;
    let (model, state, moments) = restore(&loaded, tiny())?;
    let saved = capture(&model, moments, &state)?;
    assert_eq!(original.state, saved.state);
    for (a, b) in [
        (&original.model, &saved.model),
        (
            original.optimizer.as_ref().unwrap(),
            saved.optimizer.as_ref().unwrap(),
        ),
    ] {
        assert_eq!(a.layout, b.layout);
        for (name, t) in &a.tensors {
            assert_eq!(t.data(), b.tensors[name].data());
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[path = "checkpoint/cuda.rs"]
mod cuda;
