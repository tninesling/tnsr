//! Lossless checkpoint interchange for blockwise 8-bit optimizer state.
//! Model metadata supplies parameter shapes and the caller selects Muon IDs.
use crate::{Layout, Snapshot, TensorMap, TensorView};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use tnsr_core::parameters::NamedParameters;
use tnsr_training::quantized::{BLOCK_SIZE, MomentKind, QuantizedMoment, QuantizedMoments};

fn elements(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .context("packed parameter size overflow")
}

pub fn snapshot(
    parameters: &NamedParameters,
    mut moments: HashMap<usize, QuantizedMoments>,
    is_muon: impl Fn(usize) -> bool,
) -> Result<Snapshot> {
    let mut tensors = TensorMap::new();
    let mut layout = Layout::default();
    for (name, entry) in parameters.iter() {
        let id = entry.parameter.id();
        let pair = moments
            .remove(&id)
            .with_context(|| format!("missing packed state for {name}"))?;
        ensure!(
            pair.first().element_count() == elements(entry.parameter.shape())?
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

pub fn restore(
    parameters: &NamedParameters,
    snapshot: &Snapshot,
    is_muon: impl Fn(usize) -> bool,
) -> Result<HashMap<usize, QuantizedMoments>> {
    ensure!(
        snapshot.layout.aliases.is_empty()
            && snapshot.layout.groups.len() == snapshot.tensors.len(),
        "unexpected packed aliases or groups"
    );
    let mut tensors: HashMap<_, _> = snapshot.tensors.iter().collect();
    let mut moments = HashMap::new();
    for (name, entry) in parameters.iter() {
        let id = entry.parameter.id();
        // ModelConfig fixes the original shape by name, including orientation.
        // Do not infer it from rounded word or scale counts.
        let n = elements(entry.parameter.shape())?;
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
        ensure!(
            moments
                .insert(id, QuantizedMoments::from_parts(first, second)?)
                .is_none(),
            "duplicate packed parameter {name}"
        );
    }
    ensure!(tensors.is_empty(), "unexpected packed optimizer tensors");
    Ok(moments)
}
