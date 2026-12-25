//! Stable optimizer layout and checkpoint validation, independent of device allocations.
use super::{AdamGroup, AdamMoments, parameter_groups};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
};
use tnsr_core::tensor::Parameter;

/// A single shared weight and its slots in flattened optimizer buffers.
pub struct ParameterSlot {
    pub parameter: Parameter<f32>,
    pub group: usize,
    pub range: Range<usize>,
    pub health_range: Range<usize>,
}

/// Offsets are in elements. Each parameter starts its own set of health reductions.
pub struct ResidentLayout {
    pub parameters: Vec<ParameterSlot>,
    pub padded_len: usize,
    pub health_len: usize,
}

/// Select resident optimizer storage and update arithmetic explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MomentStorage {
    Dense,
    Packed,
    /// Keep the same packed checkpoint format, use fused RN AdamW updates.
    FusedPacked,
}

impl ResidentLayout {
    /// FP32 moment and variance elements per buffer. Both the committed
    /// and staging allocations must be nonempty on CUDA. Fused AdamW needs
    /// no expanded state. Muon still decodes one velocity matrix at a time.
    pub fn moment_lengths(&self, variance_len: usize, storage: MomentStorage) -> (usize, usize) {
        match storage {
            MomentStorage::Dense => (self.padded_len, variance_len.max(1)),
            MomentStorage::Packed | MomentStorage::FusedPacked => {
                let mut sizes = (1, 1);
                for slot in &self.parameters {
                    let adam = slot.range.start < variance_len;
                    if adam && storage == MomentStorage::FusedPacked {
                        continue;
                    }
                    sizes.0 = sizes.0.max(slot.range.len());
                    if adam {
                        sizes.1 = sizes.1.max(slot.range.len());
                    }
                }
                sizes
            }
        }
    }

    /// Check identities, groups, shapes and combined lengths before opening a device.
    pub fn new(
        parameters: Vec<(Parameter<f32>, usize)>,
        groups: &[AdamGroup],
        health_width: usize,
        alignment: usize,
    ) -> Result<Self> {
        Ok(Self::with_muon(parameters, groups, health_width, alignment, &[])?.0)
    }

    /// Place AdamW parameters first, preserving stable ID order within each
    /// optimizer. All buffers share offsets, but variance ends at this prefix.
    /// The returned length is zero for an all-Muon layout.
    pub fn with_muon(
        parameters: Vec<(Parameter<f32>, usize)>,
        groups: &[AdamGroup],
        health_width: usize,
        alignment: usize,
        muon_ids: &[usize],
    ) -> Result<(Self, usize)> {
        ensure!(
            health_width > 0 && alignment > 0,
            "resident layout requires positive widths"
        );
        let unique = parameter_groups(parameters, groups)?;
        let mut matrices = HashSet::with_capacity(muon_ids.len());
        for &id in muon_ids {
            let (parameter, _) = unique.get(&id).context("unknown Muon parameter")?;
            ensure!(matrices.insert(id), "duplicate Muon parameter");
            ensure!(parameter.shape().len() == 2, "Muon requires a matrix");
        }
        let mut slots = Vec::with_capacity(unique.len());
        let mut variance_len = 0;
        let mut ordered: Vec<_> = unique.into_values().collect();
        if !matrices.is_empty() {
            ordered.sort_by_key(|(p, _)| matrices.contains(&p.id()));
        }
        let (mut offset, mut health_offset) = (0usize, 0usize);
        for (parameter, group) in ordered {
            let len = parameter
                .shape()
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .context("parameter size overflow")?;
            ensure!(
                len > 0,
                "resident parameter shape/length mismatch or empty parameter"
            );
            let end = offset
                .checked_add(len)
                .context("resident parameter total overflow")?;
            let health_end = health_offset
                .checked_add(len.div_ceil(health_width))
                .context("resident health partial count overflow")?;
            if !matrices.contains(&parameter.id()) {
                variance_len = end;
            }
            slots.push(ParameterSlot {
                parameter,
                group,
                range: offset..end,
                health_range: health_offset..health_end,
            });
            offset = end;
            health_offset = health_end;
        }
        let layout = Self {
            parameters: slots,
            padded_len: offset
                .checked_next_multiple_of(alignment)
                .context("resident padding overflow")?,
            health_len: health_offset
                .checked_next_multiple_of(alignment)
                .context("resident health padding overflow")?,
        };
        if matrices.is_empty() {
            variance_len = layout.padded_len;
        }
        Ok((layout, variance_len))
    }
}

impl AdamMoments {
    /// Validate every checkpoint value before either buffer is uploaded.
    /// Supply parameter IDs and their contiguous ranges in storage order.
    pub fn pack(
        timestep: usize,
        moments: &HashMap<usize, Self>,
        ranges: impl ExactSizeIterator<Item = (usize, Range<usize>)>,
        padded_len: usize,
    ) -> Result<Self> {
        Self::pack_with_variance(timestep, moments, ranges, padded_len, padded_len)
    }

    /// Restore a shared velocity buffer and the Adam-only variance prefix.
    /// Check the boundary against the parameter ranges, not the supplied archive.
    pub fn pack_with_variance(
        timestep: usize,
        moments: &HashMap<usize, Self>,
        ranges: impl ExactSizeIterator<Item = (usize, Range<usize>)>,
        padded_len: usize,
        variance_len: usize,
    ) -> Result<Self> {
        ensure!(
            variance_len <= padded_len,
            "variance buffer exceeds parameter storage"
        );
        ensure!(
            timestep > 0 && i32::try_from(timestep).is_ok(),
            "invalid Adam timestep"
        );
        ensure!(
            moments.len() == ranges.len(),
            "Adam parameter count mismatch"
        );
        let mut seen = std::collections::HashSet::new();
        let mut first = Vec::new();
        let mut second = Vec::new();
        for (id, range) in ranges {
            ensure!(
                seen.insert(id)
                    && first.len() == range.start
                    && !range.is_empty()
                    && range.end <= padded_len,
                "invalid Adam parameter layout"
            );
            ensure!(
                range.end <= variance_len || range.start >= variance_len,
                "variance prefix splits a parameter"
            );
            let expected = if range.end <= variance_len {
                range.len()
            } else {
                0
            };
            let state = moments.get(&id).context("missing Adam parameter state")?;
            ensure!(
                state.first.len() == range.len() && state.second.len() == expected,
                "Adam moment length mismatch for parameter {}",
                id
            );
            ensure!(
                state.first.iter().all(|x| x.is_finite())
                    && state.second.iter().all(|x| x.is_finite() && *x >= 0.),
                "invalid Adam moments for parameter {}",
                id
            );
            first.extend_from_slice(&state.first);
            second.extend_from_slice(&state.second);
        }
        first.resize(padded_len, 0.);
        second.resize(variance_len, 0.);
        Ok(Self { first, second })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tied_weights_have_one_padded_range_and_checked_moments() -> Result<()> {
        let a = Parameter::new(vec![0.; 3], vec![3]);
        let b = Parameter::new(vec![0.], vec![1]);
        let layout = ResidentLayout::new(
            vec![(b.clone(), 0), (a.clone(), 0), (a.clone(), 0)],
            &[AdamGroup::new(0.1)],
            2,
            8,
        )?;
        assert_eq!((layout.padded_len, layout.health_len), (8, 8));
        assert_eq!(layout.parameters.len(), 2);
        assert_eq!(layout.parameters[0].range, 0..3);
        assert_eq!(layout.parameters[1].health_range, 2..3);
        let mut state = HashMap::from([
            (
                a.id(),
                AdamMoments {
                    first: vec![2.; 3],
                    second: vec![4.; 3],
                },
            ),
            (
                b.id(),
                AdamMoments {
                    first: vec![1.],
                    second: vec![1.],
                },
            ),
        ]);
        let ranges = || {
            layout
                .parameters
                .iter()
                .map(|s| (s.parameter.id(), s.range.clone()))
        };
        let packed = AdamMoments::pack(3, &state, ranges(), layout.padded_len)?;
        assert_eq!(packed.first, [2., 2., 2., 1., 0., 0., 0., 0.]);
        assert_eq!(packed.second, [4., 4., 4., 1., 0., 0., 0., 0.]);
        assert!(AdamMoments::pack(0, &state, ranges(), 8).is_err());
        state.get_mut(&b.id()).unwrap().second[0] = -1.;
        assert!(AdamMoments::pack(3, &state, ranges(), 8).is_err());
        Ok(())
    }
    #[test]
    fn compact_muon_layout_and_checkpoint_are_strict() -> Result<()> {
        let a = Parameter::new(vec![0.; 6], vec![2, 3]);
        let b = Parameter::new(vec![0.; 2], vec![2]);
        let make = |ids: &[usize]| {
            ResidentLayout::with_muon(
                vec![(a.clone(), 0), (b.clone(), 0), (a.clone(), 0)],
                &[AdamGroup::new(0.01)],
                4,
                8,
                ids,
            )
        };
        assert!(make(&[a.id(), a.id()]).is_err());
        assert!(make(&[usize::MAX]).is_err());
        assert!(make(&[b.id()]).is_err());
        let (layout, n) = make(&[a.id()])?;
        assert_eq!(n, 2);
        assert_eq!(layout.parameters.len(), 2);
        assert_eq!(layout.parameters[0].parameter.id(), b.id());
        assert_eq!(layout.parameters[1].range, 2..8);
        assert_eq!(layout.parameters[1].health_range, 1..3);
        let mut m = HashMap::from([
            (
                a.id(),
                AdamMoments {
                    first: vec![1.; 6],
                    second: vec![],
                },
            ),
            (
                b.id(),
                AdamMoments {
                    first: vec![2.; 2],
                    second: vec![3.; 2],
                },
            ),
        ]);
        let pack = |m: &HashMap<usize, AdamMoments>, len| {
            AdamMoments::pack_with_variance(
                5,
                m,
                layout
                    .parameters
                    .iter()
                    .map(|s| (s.parameter.id(), s.range.clone())),
                8,
                len,
            )
        };
        let packed = pack(&m, n)?;
        assert_eq!(packed.first, [2., 2., 1., 1., 1., 1., 1., 1.]);
        assert_eq!(packed.second, [3., 3.]);
        assert!(pack(&m, 3).is_err());
        assert!(pack(&m, 8).is_err());
        m.get_mut(&a.id()).unwrap().second = vec![0.; 6];
        assert!(pack(&m, n).is_err());
        m.get_mut(&a.id()).unwrap().second.clear();
        m.get_mut(&a.id()).unwrap().first[0] = f32::NAN;
        assert!(pack(&m, n).is_err());
        Ok(())
    }

    #[test]
    fn rejects_empty_or_overflowing_shapes_and_bad_widths() {
        for (shape, width, alignment) in [
            (vec![0], 256, 1024),
            (vec![usize::MAX, 2], 256, 1024),
            (vec![usize::MAX], 256, 1024),
            (vec![1], 0, 1024),
            (vec![1], 256, 0),
        ] {
            let p = Parameter::new(vec![], shape);
            assert!(
                ResidentLayout::new(vec![(p, 0)], &[AdamGroup::new(0.1)], width, alignment)
                    .is_err()
            );
        }
    }
}
