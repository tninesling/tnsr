//! Native packed checkpoints store U32 words and original FP32 scales.
//! Legacy archives split each packed word across two finite FP32 limbs.

use super::{NamedParameters, RotaryDecoder};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use tnsr::training::quantized::{BLOCK_SIZE, MomentKind, QuantizedMoment, QuantizedMoments};
use tnsr_io::{Layout, Snapshot, TensorMap, TensorView};

fn prefix(key: &str, name: &str, shape: &[usize]) -> String {
    // Packed dimensions alone cannot distinguish transposes or short tails.
    let dims = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("x");
    format!("q8.v1.{key}.{dims}.{name}")
}

#[cfg(test)]
fn halves(words: &[u32]) -> Vec<f32> {
    words
        .iter()
        .flat_map(|w| {
            let [a, b, c, d] = w.to_le_bytes();
            [
                f32::from(u16::from_le_bytes([a, b])),
                f32::from(u16::from_le_bytes([c, d])),
            ]
        })
        .collect()
}

fn words(values: &[f32]) -> Result<Vec<u32>> {
    ensure!(values.len().is_multiple_of(2), "incomplete packed word");
    ensure!(
        values
            .iter()
            .all(|v| (0.0..=65535.0).contains(v) && v.fract() == 0.),
        "invalid packed u16 limb"
    );
    Ok(values
        .chunks_exact(2)
        .map(|x| u32::from(x[0] as u16) | (u32::from(x[1] as u16) << 16))
        .collect())
}

#[cfg(test)]
pub(super) fn encode(
    model: &RotaryDecoder,
    mut moments: HashMap<usize, QuantizedMoments>,
    is_muon: impl Fn(usize) -> bool,
) -> Result<NamedParameters> {
    let mut archive = NamedParameters::default();
    for (name, p) in model.parameters().iter() {
        let id = p.parameter.id();
        let m = moments
            .remove(&id)
            .with_context(|| format!("missing packed state for {name}"))?;
        let shape = p.parameter.shape();
        ensure!(
            m.first().element_count() == shape.iter().product::<usize>()
                && m.second().is_none() == is_muon(id),
            "packed moment layout mismatch for {name}"
        );
        for (key, moment) in [("first", Some(m.first())), ("second", m.second())] {
            let Some(moment) = moment else { continue };
            let base = prefix(key, name, shape);
            archive.insert(
                format!("{base}.words"),
                halves(moment.words()),
                vec![moment.words().len(), 2],
                p.group.clone(),
            )?;
            archive.insert(
                format!("{base}.scales"),
                moment.scales().to_vec(),
                vec![moment.scales().len()],
                p.group.clone(),
            )?;
        }
    }
    ensure!(moments.is_empty(), "unexpected packed optimizer state");
    Ok(archive)
}

pub(super) fn snapshot(
    model: &RotaryDecoder,
    mut moments: HashMap<usize, QuantizedMoments>,
    is_muon: impl Fn(usize) -> bool,
) -> Result<Snapshot> {
    let mut tensors = TensorMap::new();
    let mut layout = Layout::default();
    for (name, entry) in model.parameters().iter() {
        let id = entry.parameter.id();
        let pair = moments
            .remove(&id)
            .with_context(|| format!("missing packed state for {name}"))?;
        ensure!(
            pair.first().element_count() == entry.parameter.shape().iter().product::<usize>()
                && pair.second().is_none() == is_muon(id),
            "packed moment layout mismatch for {name}"
        );
        for (key, moment) in [("first", Some(pair.first())), ("second", pair.second())] {
            let Some(moment) = moment else { continue };
            let words = TensorView::from_u32(vec![moment.words().len()], moment.words())?;
            let scales = TensorView::from_f32(vec![moment.scales().len()], moment.scales())?;
            for (field, view) in [("words", words), ("scales", scales)] {
                let path = format!("{key}.{field}.{name}");
                layout.groups.insert(path.clone(), entry.group.clone());
                tensors.insert(path, view);
            }
        }
    }
    ensure!(moments.is_empty(), "unexpected packed optimizer state");
    Ok(Snapshot { tensors, layout })
}

pub(super) fn restore(
    model: &RotaryDecoder,
    snapshot: &Snapshot,
    is_muon: impl Fn(usize) -> bool,
) -> Result<HashMap<usize, QuantizedMoments>> {
    ensure!(
        snapshot.layout.aliases.is_empty(),
        "unexpected packed aliases"
    );
    let mut tensors: HashMap<_, _> = snapshot.tensors.iter().collect();
    let mut moments = HashMap::new();
    for (name, entry) in model.parameters().iter() {
        let id = entry.parameter.id();
        // ModelConfig fixes the original shape by name, including orientation.
        // Do not infer it from rounded word or scale counts.
        let n = entry.parameter.shape().iter().product::<usize>();
        let mut read = |key: &str, kind| {
            let mut take = |field: &str, count| {
                let path = format!("{key}.{field}.{name}");
                let tensor = tensors
                    .remove(&path)
                    .with_context(|| format!("missing {path}"))?;
                ensure!(
                    snapshot.layout.groups.get(&path) == Some(&entry.group)
                        && tensor.shape() == [count],
                    "wrong group or shape for {path}"
                );
                Ok(tensor)
            };
            let words = take("words", n.div_ceil(4))?.to_u32()?;
            let scales = take("scales", n.div_ceil(BLOCK_SIZE))?.to_f32()?;
            QuantizedMoment::from_parts(kind, n, words, scales)
                .with_context(|| format!("invalid {key} moment for {name}"))
        };
        let first = read("first", MomentKind::First)?;
        let second = (!is_muon(id))
            .then(|| read("second", MomentKind::Second))
            .transpose()?;
        moments.insert(id, QuantizedMoments::from_parts(first, second)?);
    }
    ensure!(tensors.is_empty(), "unexpected packed optimizer tensors");
    Ok(moments)
}

pub(super) fn decode(
    model: &RotaryDecoder,
    archive: &NamedParameters,
    is_muon: impl Fn(usize) -> bool,
) -> Result<HashMap<usize, QuantizedMoments>> {
    let mut entries: HashMap<_, _> = archive.iter().collect();
    let mut moments = HashMap::new();
    for (name, p) in model.parameters().iter() {
        let id = p.parameter.id();
        let shape = p.parameter.shape();
        let n = shape.iter().product::<usize>();
        let mut read = |key: &str, kind: MomentKind| -> Result<QuantizedMoment> {
            let base = prefix(key, name, shape);
            let mut values = |field: &str, expected: &[usize]| {
                let path = format!("{base}.{field}");
                let item = entries
                    .remove(path.as_str())
                    .with_context(|| format!("missing {path}"))?;
                ensure!(
                    item.group == p.group && item.parameter.shape() == expected,
                    "wrong group or shape for {path}"
                );
                item.parameter.values()
            };
            let packed = words(&values("words", &[n.div_ceil(4), 2])?)?;
            let scales = values("scales", &[n.div_ceil(BLOCK_SIZE)])?;
            QuantizedMoment::from_parts(kind, n, packed, scales)
                .with_context(|| format!("invalid {base}"))
        };
        let first = read("first", MomentKind::First)?;
        let second = if is_muon(id) {
            None
        } else {
            Some(read("second", MomentKind::Second)?)
        };
        let state = QuantizedMoments::from_parts(first, second)?;
        ensure!(
            moments.insert(id, state).is_none(),
            "duplicate packed state for {name}"
        );
    }
    ensure!(entries.is_empty(), "unexpected packed optimizer tensors");
    Ok(moments)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tnsr::{nn::RotaryDecoderConfig, training::AdamMoments};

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

    fn fixture(model: &RotaryDecoder, muon: &[usize]) -> Result<HashMap<usize, QuantizedMoments>> {
        model
            .parameters()
            .iter()
            .map(|(_, p)| {
                let id = p.parameter.id();
                let n = p.parameter.shape().iter().product::<usize>();
                let first: Vec<f32> = (0..n).map(|i| (i % 31) as f32 - 14.25).collect();
                let second = if muon.contains(&id) {
                    vec![]
                } else {
                    first.iter().map(|x| x * x).collect()
                };
                Ok((
                    id,
                    QuantizedMoments::encode(&AdamMoments { first, second })?,
                ))
            })
            .collect()
    }

    #[test]
    fn packed_state_restores_exactly_across_parameter_ids() -> Result<()> {
        let a = tiny(7)?;
        let b = tiny(9)?;
        let first = a.muon_parameter_ids();
        let next = b.muon_parameter_ids();
        for hybrid in [false, true] {
            let input = fixture(&a, if hybrid { &first } else { &[] })?;
            let expected = fixture(&b, if hybrid { &next } else { &[] })?;
            let mut archive = encode(&a, input, |id| hybrid && first.contains(&id))?;
            assert_eq!(
                decode(&b, &archive, |id| hybrid && next.contains(&id))?,
                expected
            );
            assert!(decode(&b, &archive, |id| !hybrid && next.contains(&id)).is_err());
            archive.insert("unexpected".into(), vec![0.], vec![1], "train".into())?;
            assert!(decode(&b, &archive, |id| hybrid && next.contains(&id)).is_err());
        }
        Ok(())
    }

    #[test]
    fn shape_and_policy_are_checked() -> Result<()> {
        let model = tiny(7)?;
        let ids = model.muon_parameter_ids();
        let mut input = fixture(&model, &ids)?;
        assert!(encode(&model, input.clone(), |_| false).is_err());
        input.insert(
            ids[0],
            QuantizedMoments::encode(&AdamMoments {
                first: vec![1.; 3],
                second: vec![],
            })?,
        );
        assert!(encode(&model, input, |id| ids.contains(&id)).is_err());
        assert_ne!(prefix("first", "x", &[2, 3]), prefix("first", "x", &[3, 2]));
        Ok(())
    }

    #[test]
    fn word_codec_includes_nan_patterns_and_zero_padding() -> Result<()> {
        let raw = [u32::MAX, 0x80000000, 0x007fa901, 0x00001234];
        assert_eq!(words(&halves(&raw))?, raw);
        for invalid in [0.5, -1., 65536., f32::NAN, f32::INFINITY] {
            assert!(words(&[0., invalid]).is_err());
        }
        let q = QuantizedMoment::encode(MomentKind::First, &[1., -1., 0.5])?;
        let mut restored = words(&halves(q.words()))?;
        assert_eq!(restored[0] >> 24, 0);
        restored[0] |= 1 << 24;
        assert!(
            QuantizedMoment::from_parts(MomentKind::First, 3, restored, q.scales().to_vec())
                .is_err()
        );
        Ok(())
    }
}
