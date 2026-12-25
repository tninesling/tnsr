//! Publish model, optimizer state and the next row together at an update boundary.
mod packed;

use super::State;
use anyhow::{Context, Result, ensure};
use serde_json::{json, to_value};
use std::{collections::HashMap, path::Path};
use tnsr::{
    parameters::NamedParameters,
    training::{AdamMoments, MuonConfig, TokenCosineSchedule, quantized::QuantizedMoments},
};
use tnsr_io::{Bundle, Snapshot};
use tnsr_lm::Decoder as RotaryDecoder;

#[cfg(feature = "cuda")]
use tnsr::training::{ResidentAdam, checkpoint::CheckpointWriter};

const APPLICATION: &str = "rust-lm";
const PACKING: &str = "block256_i8_u8_v1";

pub(super) enum Moments {
    Dense(HashMap<usize, AdamMoments>),
    Packed(HashMap<usize, QuantizedMoments>),
}

// Check invariants available offline. Training additionally replays the data
// cursor and compares every saved setting with the requested run.
fn policy(state: &State, model: &RotaryDecoder) -> Result<(bool, Vec<usize>)> {
    ensure!(
        state.rows_per_update > 0
            && state.step.checked_mul(state.rows_per_update) == Some(state.next_row)
            && state
                .training_seconds
                .is_none_or(|s| s.is_finite() && s >= 0.),
        "invalid training cursor"
    );
    let schedule = &state.schedule;
    let cosine = TokenCosineSchedule::new(
        serde_json::from_value(schedule["peak"].clone())?,
        serde_json::from_value(schedule["total"].clone())?,
    )?;
    ensure!(
        schedule["name"] == "cosine"
            && schedule["warmup"] == cosine.warmup()
            && schedule["floor_ratio"] == 0.1
            && state.valid_tokens <= cosine.total(),
        "incompatible Rust LM schedule"
    );
    let optimizer = &state.optimizer;
    let packed = optimizer.get("moments").is_some();
    ensure!(
        !packed || optimizer["moments"] == PACKING,
        "unsupported optimizer packing"
    );
    let ids = match optimizer["name"].as_str() {
        Some("AdamW") if optimizer.get("muon").is_none() => vec![],
        Some("Muon") => {
            let muon = &optimizer["muon"];
            ensure!(
                muon["variant"] == "nesterov_quintic_v1"
                    && muon["routing"] == "decoder_matrices_v1",
                "unsupported Muon routing or variant"
            );
            serde_json::from_value::<MuonConfig>(muon.clone())?.validate()?;
            model.muon_parameter_ids()
        }
        _ => anyhow::bail!("unsupported Rust LM optimizer"),
    };
    Ok((packed, ids))
}

fn bundle(state: &State, model: &RotaryDecoder, moments: Moments) -> Result<Bundle> {
    let (packed, ids) = policy(state, model)?;
    ensure!(
        packed == matches!(moments, Moments::Packed(_)),
        "optimizer precision mismatch"
    );
    let is_muon = |id| ids.contains(&id);
    let optimizer = match moments {
        Moments::Packed(values) => tnsr_io::packed::snapshot(model.parameters(), values, is_muon)?,
        Moments::Dense(values) => Snapshot::capture(&encode(model, values, is_muon)?)?,
    };
    Ok(Bundle {
        application: APPLICATION.into(),
        model: Snapshot::capture(model.parameters())?,
        optimizer: Some(optimizer),
        config: to_value(model.config())?,
        state: Some(to_value(state)?),
    })
}

#[cfg(feature = "cuda")]
pub fn save(
    root: &Path,
    state: &State,
    model: &RotaryDecoder,
    adam: &ResidentAdam,
    writer: Option<&mut CheckpointWriter>,
) -> Result<()> {
    let prepare = || -> Result<_> {
        let dest = root.join(format!("step-{}", state.step));
        ensure!(!dest.try_exists()?, "checkpoint already exists");
        let moments = if adam.uses_packed_moments() {
            Moments::Packed(adam.packed_moments()?)
        } else {
            Moments::Dense(adam.moments()?)
        };
        let saved = bundle(state, model, moments)?;
        Ok(move || saved.publish(&dest))
    };
    match writer {
        Some(w) => w.submit(prepare),
        None => prepare()?(),
    }
}

fn archive_config(step: usize, packed: bool) -> serde_json::Value {
    if packed {
        json!({"step":step, "format":PACKING})
    } else {
        json!({"step":step})
    }
}

/// Load all payloads at once. Do not reopen a path to look up the optimizer
/// after validating a different generation of the model and state.
pub(super) fn resume(path: &Path) -> Result<(State, RotaryDecoder, Moments)> {
    let (state, model, native) = if tnsr_io::is_bundle(path)? {
        let saved = Bundle::resume(path, APPLICATION)?;
        let (state, model) = super::load_bundle(&saved)?;
        (state, model, saved.optimizer)
    } else {
        ensure!(
            !path.join("grpo.json").try_exists()?,
            "unexpected GRPO checkpoint"
        );
        let (state, model) = super::load_legacy(path)?;
        (state, model, None)
    };
    let (packed, ids) = policy(&state, &model)?;
    let is_muon = |id| ids.contains(&id);
    let moments = if let Some(archive) = native {
        if packed {
            Moments::Packed(tnsr_io::packed::restore(
                model.parameters(),
                &archive,
                is_muon,
            )?)
        } else {
            Moments::Dense(decode(&model, &archive.load_weights()?, is_muon)?)
        }
    } else {
        let (archive, config) = NamedParameters::load(path.join("optimizer"))?;
        ensure!(
            config == archive_config(state.step, packed),
            "incompatible optimizer archive"
        );
        if packed {
            Moments::Packed(packed::decode(&model, &archive, is_muon)?)
        } else {
            Moments::Dense(decode(&model, &archive, is_muon)?)
        }
    };
    Ok((state, model, moments))
}

/// Validate and detach a complete generation without constructing a CUDA owner.
pub fn import_lm(path: &Path) -> Result<Bundle> {
    let (state, model, moments) = resume(path)?;
    bundle(&state, &model, moments)
}

#[cfg(feature = "cuda")]
impl Moments {
    pub(super) fn restore(self, step: usize, adam: &mut ResidentAdam) -> Result<()> {
        match self {
            Self::Packed(values) => adam.restore_packed_moments(step, &values),
            Self::Dense(values) => adam.restore_moments(step, &values),
        }
    }
}

// A Muon matrix stores its velocity in first.<name>. No second moment
// is allocated or serialized. AdamW keeps both original tensor names.
fn encode(
    model: &RotaryDecoder,
    mut moments: HashMap<usize, AdamMoments>,
    is_muon: impl Fn(usize) -> bool,
) -> Result<NamedParameters> {
    let mut archive = NamedParameters::default();
    for (name, p) in model.parameters().iter() {
        let id = p.parameter.id();
        let m = moments
            .remove(&id)
            .with_context(|| format!("missing optimizer state for {name}"))?;
        ensure!(
            m.second.is_empty() == is_muon(id),
            "incompatible second moment for {name}"
        );
        for (key, values) in [("first", m.first), ("second", m.second)] {
            if key == "second" && values.is_empty() {
                continue;
            }
            ensure!(
                key != "second" || values.iter().all(|v| *v >= 0.),
                "negative variance for {name}"
            );
            archive.insert(
                format!("{key}.{name}"),
                values,
                p.parameter.shape().clone(),
                p.group.clone(),
            )?;
        }
    }
    ensure!(moments.is_empty(), "unexpected optimizer state");
    Ok(archive)
}

fn decode(
    model: &RotaryDecoder,
    archive: &NamedParameters,
    is_muon: impl Fn(usize) -> bool,
) -> Result<HashMap<usize, AdamMoments>> {
    let mut moments = HashMap::new();
    ensure!(archive.aliases().is_empty(), "unexpected optimizer aliases");
    let mut entries: HashMap<_, _> = archive.iter().collect();
    for (name, p) in model.parameters().iter() {
        let id = p.parameter.id();
        let mut values = |key| {
            let path = format!("{key}.{name}");
            let entry = entries
                .remove(path.as_str())
                .with_context(|| format!("missing {path}"))?;
            ensure!(
                entry.group == p.group && entry.parameter.shape() == p.parameter.shape(),
                "wrong group or shape for {path}"
            );
            let values = entry.parameter.values()?;
            ensure!(
                key != "second" || values.iter().all(|v| *v >= 0.),
                "negative variance for {name}"
            );
            Ok::<_, anyhow::Error>(values)
        };
        moments.insert(
            id,
            AdamMoments {
                first: values("first")?,
                second: if is_muon(id) {
                    Vec::new()
                } else {
                    values("second")?
                },
            },
        );
    }
    ensure!(entries.is_empty(), "unexpected optimizer tensors");
    Ok(moments)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tnsr::nn::RotaryDecoderConfig;

    fn tiny(seed: u64) -> Result<RotaryDecoder> {
        RotaryDecoder::new(
            RotaryDecoderConfig {
                vocab: 17,
                width: 16,
                heads: 4,
                hidden: 32,
                max_sequence: 16,
                layers: 1,
                ..RotaryDecoderConfig::RUST_126M
            },
            seed,
        )
    }

    fn moments(model: &RotaryDecoder, muon: &[usize]) -> HashMap<usize, AdamMoments> {
        model
            .parameters()
            .iter()
            .enumerate()
            .map(|(i, (_, p))| {
                let n = p.parameter.shape().iter().product();
                let id = p.parameter.id();
                (
                    id,
                    AdamMoments {
                        first: vec![i as f32 + 0.5; n],
                        second: if muon.contains(&id) {
                            vec![]
                        } else {
                            vec![i as f32 + 1.0; n]
                        },
                    },
                )
            })
            .collect()
    }

    #[test]
    fn optimizer_roundtrip_uses_names_across_fresh_parameter_ids() -> Result<()> {
        let initial = tiny(13)?;
        let resumed = tiny(17)?;
        let muon = initial.muon_parameter_ids();
        let next = resumed.muon_parameter_ids();
        let mixed = encode(&initial, moments(&initial, &muon), |id| muon.contains(&id))?;
        let adam = encode(&initial, moments(&initial, &[]), |_| false)?;
        assert_eq!(adam.iter().count(), 2 * initial.parameters().iter().count());
        assert_eq!(mixed.iter().count(), adam.iter().count() - muon.len());
        assert!(mixed.get("second.token.weight", &[17, 16]).is_ok());
        assert!(mixed.get("second.layer.0.qkv.weight", &[48, 16]).is_err());
        assert_eq!(
            decode(&resumed, &mixed, |id| next.contains(&id))?,
            moments(&resumed, &next)
        );
        assert_eq!(decode(&resumed, &adam, |_| false)?, moments(&resumed, &[]));
        assert!(decode(&resumed, &mixed, |_| false).is_err());
        assert!(decode(&resumed, &adam, |id| next.contains(&id)).is_err());
        Ok(())
    }

    #[test]
    fn reject_wrong_moment_layout() -> Result<()> {
        let model = tiny(42)?;
        let muon = model.muon_parameter_ids();
        let is_muon = |id| muon.contains(&id);
        assert!(encode(&model, moments(&model, &[]), is_muon).is_err());
        assert!(encode(&model, moments(&model, &muon), |_| false).is_err());
        let mut wrong = muon.clone();
        wrong[0] = model.parameters().get("token.weight", &[17, 16])?.id();
        let swapped = encode(&model, moments(&model, &wrong), |id| wrong.contains(&id))?;
        assert!(decode(&model, &swapped, is_muon).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod migration;
