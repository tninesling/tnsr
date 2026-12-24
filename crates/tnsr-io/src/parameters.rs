use crate::{Dtype, Layout, Snapshot, TensorMap, TensorView, codec::validate_name};
use anyhow::{Context, Result, bail, ensure};
use tnsr_core::parameters::NamedParameters;

impl Snapshot {
    /// Copy the values at a completed update while the trainer is quiescent.
    /// Subsequent updates cannot change the snapshot.
    pub fn capture(parameters: &NamedParameters) -> Result<Self> {
        let mut tensors = TensorMap::new();
        let mut layout = Layout {
            aliases: parameters.aliases().clone(),
            ..Layout::default()
        };
        for (name, entry) in parameters.iter() {
            let values = entry
                .parameter
                .values()
                .with_context(|| format!("read {name}"))?;
            let view = TensorView::from_f32(entry.parameter.shape().clone(), &values)?;
            tensors.insert(name.into(), view);
            layout.groups.insert(name.into(), entry.group.clone());
        }
        let snapshot = Self { tensors, layout };
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Build fresh FP32 parameters without mutating a live model. Callers must
    /// check the resulting names, shapes and groups against their architecture.
    pub fn load_weights(&self) -> Result<NamedParameters> {
        self.validate()?;
        let mut parameters = NamedParameters::default();
        for (name, view) in &self.tensors {
            parameters.insert(
                name.clone(),
                view.to_f32()
                    .with_context(|| format!("{name}: expected FP32"))?,
                view.shape().to_vec(),
                self.layout.groups[name].clone(),
            )?;
        }
        for (alias, canonical) in &self.layout.aliases {
            parameters.insert_alias(alias.clone(), canonical)?;
        }
        Ok(parameters)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let Layout {
            groups,
            aliases,
            order,
        } = &self.layout;
        ensure!(!self.tensors.is_empty(), "empty tensor snapshot");
        ensure!(
            self.tensors.keys().eq(groups.keys()),
            "tensor names and group keys must match exactly"
        );
        for (name, view) in &self.tensors {
            validate_name(name)?;
            ensure!(!groups[name].is_empty(), "{name}: empty group");
            match view.dtype() {
                Dtype::F32 => ensure!(
                    view.words()
                        .all(|bytes| f32::from_le_bytes(bytes).is_finite()),
                    "{name}: nonfinite training value"
                ),
                Dtype::U32 => (),
                dtype => bail!("{name}: unsupported training dtype {dtype:?}"),
            }
        }
        for (alias, canonical) in aliases {
            validate_name(alias)?;
            ensure!(
                !self.tensors.contains_key(alias) && self.tensors.contains_key(canonical),
                "invalid alias {alias} -> {canonical}"
            );
        }
        // Order, when specified, is a permutation of canonical names only.
        if !order.is_empty() {
            let mut names: Vec<_> = order.iter().collect();
            names.sort_unstable();
            ensure!(
                names.into_iter().eq(self.tensors.keys()),
                "invalid tensor order"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decode, encode};
    use std::sync::Arc;

    fn fixture() -> Result<NamedParameters> {
        let mut weights = NamedParameters::default();
        for (name, group) in [("embed", "policy"), ("critic", "value")] {
            weights.insert(name.into(), vec![-0.0, 1.25], vec![2], group.into())?;
        }
        weights.insert_alias("head".into(), "embed")?;
        Ok(weights)
    }

    #[test]
    fn detached_round_trip_preserves_only_explicit_ties() -> Result<()> {
        let original = fixture()?;
        let mut snapshot = Snapshot::capture(&original)?;
        original.get("embed", &[2])?.set_values(vec![9., 10.])?;
        snapshot.tensors = decode(encode(&snapshot.tensors)?)?;
        assert_eq!(snapshot.tensors.len(), 2);
        let loaded = snapshot.load_weights()?;
        let embed = loaded.get("embed", &[2])?;
        let critic = loaded.get("critic", &[2])?;
        let head = loaded.get("head", &[2])?;
        assert_eq!(embed.values()?[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(embed.values()?, critic.values()?);
        assert_ne!(embed.id(), original.get("embed", &[2])?.id());
        assert_ne!(embed.id(), critic.id());
        assert_eq!(embed.id(), head.id());
        let again = loaded.get("embed", &[2])?;
        assert!(Arc::ptr_eq(&embed.storage(), &again.storage()));
        head.set_values(vec![2., 3.])?;
        assert_eq!(embed.values()?, vec![2., 3.]);
        assert_eq!(critic.values()?, vec![-0.0, 1.25]);
        assert_eq!(
            loaded
                .iter()
                .map(|(name, entry)| (name, entry.group.as_str()))
                .collect::<Vec<_>>(),
            [("critic", "value"), ("embed", "policy")]
        );
        assert_eq!(Snapshot::capture(&loaded)?.layout, snapshot.layout);
        Ok(())
    }

    #[test]
    fn rejects_malformed_layouts_before_import() -> Result<()> {
        let mut snapshot = Snapshot::capture(&fixture()?)?;
        snapshot.layout.order = vec!["embed".into(), "critic".into()];
        snapshot.validate()?;
        let reject = |change: fn(&mut Layout)| {
            let mut bad = snapshot.clone();
            change(&mut bad.layout);
            assert!(bad.load_weights().is_err());
        };
        reject(|l| {
            l.groups.remove("critic");
        });
        reject(|l| {
            l.groups.insert("extra".into(), "policy".into());
        });
        reject(|l| {
            l.groups.insert("embed".into(), String::new());
        });
        reject(|l| {
            l.aliases.insert("critic".into(), "embed".into());
        });
        reject(|l| {
            l.aliases.insert("other".into(), "head".into());
        });
        reject(|l| {
            l.aliases.insert("head".into(), "missing".into());
        });
        reject(|l| l.order[0] = "head".into());
        reject(|l| l.order[0] = "critic".into());
        reject(|l| l.order.truncate(1));
        Ok(())
    }

    #[test]
    fn rejects_nonfinite_weights_and_implicit_type_conversion() -> Result<()> {
        let original = fixture()?;
        original
            .get("critic", &[2])?
            .set_values(vec![0., f32::NAN])?;
        assert!(Snapshot::capture(&original).is_err());
        let mut snapshot = Snapshot::capture(&fixture()?)?;
        snapshot.tensors.insert(
            "embed".into(),
            TensorView::from_u32(vec![2], &[0, u32::MAX])?,
        );
        snapshot.validate()?;
        assert!(snapshot.load_weights().is_err());
        Ok(())
    }
}
