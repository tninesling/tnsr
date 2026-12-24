//! Double-buffered packed moments with shared FP32 workspace for one parameter.
//! All dispatch is serial on the resident stream. Commit only after both the
//! update health reduction and the scale checks pass for the entire model.
use super::{
    ResidentAdam, ResidentParameter,
    quantized::{MomentCodec, PackedMoment},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use std::{collections::HashMap, sync::Arc};
use tnsr_training::quantized::{MomentKind, QuantizedMoments};

struct Slot {
    codec: Arc<MomentCodec>,
    current: PackedMoment,
    next: PackedMoment,
}

impl Slot {
    fn swap(&mut self) {
        std::mem::swap(&mut self.current, &mut self.next);
    }
}

pub(super) struct Entry {
    first: Slot,
    second: Option<Slot>,
    len: usize,
}

impl Entry {
    pub(super) fn allocate(
        parameters: &[ResidentParameter],
        stream: &Arc<CudaStream>,
    ) -> Result<Vec<Self>> {
        let mut codecs = HashMap::new();
        let mut slot = |len, kind| -> Result<Slot> {
            let key = (len, kind == MomentKind::Second);
            if let std::collections::hash_map::Entry::Vacant(entry) = codecs.entry(key) {
                entry.insert(Arc::new(MomentCodec::new(stream.clone(), len, kind)?));
            }
            let codec = codecs[&key].clone();
            Ok(Slot {
                current: codec.alloc()?,
                next: codec.alloc()?,
                codec,
            })
        };
        parameters
            .iter()
            .map(|p| {
                let len = p.range.len();
                Ok(Self {
                    first: slot(len, MomentKind::First)?,
                    second: p
                        .muon_shape
                        .is_none()
                        .then(|| slot(len, MomentKind::Second))
                        .transpose()?,
                    len,
                })
            })
            .collect()
    }

    pub(super) fn decode(
        &self,
        first: &mut CudaSlice<f32>,
        second: &mut CudaSlice<f32>,
    ) -> Result<usize> {
        self.first
            .codec
            .decode(&self.first.current, &mut first.slice_mut(..self.len))?;
        if let Some(v) = &self.second {
            v.codec
                .decode(&v.current, &mut second.slice_mut(..self.len))?;
        }
        Ok(1 + usize::from(self.second.is_some()))
    }

    pub(super) fn encode(
        &mut self,
        first: &CudaSlice<f32>,
        second: &CudaSlice<f32>,
    ) -> Result<usize> {
        self.first
            .codec
            .encode(&first.slice(..self.len), &mut self.first.next)?;
        if let Some(v) = &mut self.second {
            v.codec.encode(&second.slice(..self.len), &mut v.next)?;
        }
        Ok(1 + usize::from(self.second.is_some()))
    }

    pub(super) fn enqueue_check(
        &self,
        health: &mut CudaSlice<f32>,
        offset: usize,
    ) -> Result<usize> {
        self.first
            .codec
            .enqueue_check(&self.first.next, &mut health.slice_mut(offset..offset + 1))?;
        if let Some(v) = &self.second {
            v.codec
                .enqueue_check(&v.next, &mut health.slice_mut(offset + 1..offset + 2))?;
        }
        Ok(1 + usize::from(self.second.is_some()))
    }

    pub(super) fn commit(&mut self) {
        self.first.swap();
        if let Some(v) = &mut self.second {
            v.swap();
        }
    }
}

impl ResidentAdam {
    pub fn uses_packed_moments(&self) -> bool {
        self.compact.is_some()
    }

    /// Exact checkpoint payload. Decoding and re-encoding floats can change scales.
    pub fn packed_moments(&self) -> Result<HashMap<usize, QuantizedMoments>> {
        let packed = self
            .compact
            .as_ref()
            .context("optimizer uses FP32 moments")?;
        self.parameters
            .iter()
            .zip(packed)
            .map(|(p, entry)| {
                Ok((
                    p.id,
                    QuantizedMoments::from_parts(
                        entry.first.current.download()?,
                        entry
                            .second
                            .as_ref()
                            .map(|v| v.current.download())
                            .transpose()?,
                    )?,
                ))
            })
            .collect()
    }

    /// Restore checked payloads into staging first, leaving current moments
    /// unchanged if a later parameter or transfer fails validation.
    pub fn restore_packed_moments(
        &mut self,
        step: usize,
        states: &HashMap<usize, QuantizedMoments>,
    ) -> Result<()> {
        ensure!(
            step > 0 && !self.active && self.timestep == 0,
            "restore requires a fresh owner and positive step"
        );
        let packed = self
            .compact
            .as_mut()
            .context("optimizer uses FP32 moments")?;
        ensure!(
            states.len() == packed.len(),
            "unexpected packed state count"
        );
        for (p, entry) in self.parameters.iter().zip(packed.iter_mut()) {
            let state = states.get(&p.id).context("missing packed state")?;
            entry.first.next = entry.first.codec.upload(state.first())?;
            match (&mut entry.second, state.second()) {
                (Some(v), Some(src)) => v.next = v.codec.upload(src)?,
                (None, None) => (),
                _ => anyhow::bail!("packed variance layout mismatch"),
            }
        }
        self.stream.synchronize()?;
        for entry in packed {
            entry.commit();
        }
        self.timestep = step;
        Ok(())
    }
}
