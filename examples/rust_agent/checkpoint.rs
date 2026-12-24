//! Publish model, optimizer state and the next row together at an update boundary.
mod packed;
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use tnsr::{parameters::NamedParameters, training::AdamMoments};
use tnsr_lm::Decoder as RotaryDecoder;

#[cfg(feature = "cuda")]
use {
    super::State,
    serde_json::{json, to_value},
    std::{fs, path::Path},
    tnsr::training::ResidentAdam,
    tnsr::training::checkpoint::CheckpointWriter,
};

// A regular clone shares parameter handles. Copy every value before the next
// optimizer update to keep background serialization independent of the device.
fn snapshot(source: &NamedParameters) -> Result<NamedParameters> {
    let mut result = NamedParameters::default();
    for (name, entry) in source.iter() {
        result.insert(
            name.to_owned(),
            entry.parameter.values()?,
            entry.parameter.shape().clone(),
            entry.group.clone(),
        )?;
    }
    Ok(result)
}

#[test]
fn snapshot_is_independent_of_subsequent_updates() -> Result<()> {
    let mut params = NamedParameters::default();
    params.insert("weight".into(), vec![1.0], vec![1], "matrix".into())?;
    let saved = snapshot(&params)?;
    params.get("weight", &[1])?.set_values(vec![2.0])?;
    assert_eq!(saved.get("weight", &[1])?.values()?, [1.0]);
    Ok(())
}

#[cfg(feature = "cuda")]
pub fn save(
    root: &Path,
    state: &State,
    model: &RotaryDecoder,
    adam: &ResidentAdam,
    writer: Option<&mut CheckpointWriter>,
) -> Result<()> {
    let background = writer.is_some();
    let prepare = || -> Result<_> {
        let dest = root.join(format!("step-{}", state.step));
        ensure!(!dest.try_exists()?, "checkpoint already exists");
        let temp = root.join(format!(".step-{}-{}.tmp", state.step, std::process::id()));
        let weights = if background {
            snapshot(model.parameters())?
        } else {
            model.parameters().clone()
        };
        let config = to_value(model.config())?;
        let archive = if adam.uses_packed_moments() {
            packed::encode(model, adam.packed_moments()?, |id| adam.is_muon(id))?
        } else {
            encode(model, adam.moments()?, |id| adam.is_muon(id))?
        };
        let metadata = archive_config(state.step, adam.uses_packed_moments());
        let state_bytes = serde_json::to_vec_pretty(state)?;
        Ok(move || -> Result<()> {
            fs::create_dir(&temp)?;
            weights.save(temp.join("model"), config)?;
            archive.save(temp.join("optimizer"), metadata)?;
            fs::write(temp.join("state.json"), state_bytes)?;
            fs::rename(&temp, &dest)?;
            Ok(())
        })
    };
    match writer {
        Some(w) => w.submit(prepare),
        None => prepare()?(),
    }
}

#[cfg(feature = "cuda")]
fn archive_config(step: usize, packed: bool) -> serde_json::Value {
    if packed {
        json!({"step":step, "format":"block256_i8_u8_v1"})
    } else {
        json!({"step":step})
    }
}

#[cfg(feature = "cuda")]
pub fn restore(
    path: &Path,
    step: usize,
    model: &RotaryDecoder,
    adam: &mut ResidentAdam,
) -> Result<()> {
    let (archive, config) = NamedParameters::load(path.join("optimizer"))?;
    ensure!(
        config == archive_config(step, adam.uses_packed_moments()),
        "incompatible optimizer archive"
    );
    if adam.uses_packed_moments() {
        let moments = packed::decode(model, &archive, |id| adam.is_muon(id))?;
        return adam.restore_packed_moments(step, &moments);
    }
    let moments = decode(model, &archive, |id| adam.is_muon(id))?;
    adam.restore_moments(step, &moments)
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
    let mut expected = 0;
    for (name, p) in model.parameters().iter() {
        let id = p.parameter.id();
        let mut values = |key| {
            expected += 1;
            archive
                .get(&format!("{key}.{name}"), p.parameter.shape())?
                .values()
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
    ensure!(
        archive.iter().count() == expected,
        "unexpected optimizer tensors"
    );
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
