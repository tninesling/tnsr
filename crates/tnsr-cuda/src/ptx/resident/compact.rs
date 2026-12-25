//! Double-buffered packed moments with optional fused AdamW updates.
//! All dispatch is serial on the resident stream. Commit only after both the
//! update health reduction and the scale checks pass for the entire model.
use super::{
    ResidentAdam, ResidentParameter,
    quantized::{MomentCodec, PackedMoment},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg,
};
use std::{collections::HashMap, sync::Arc};
use tnsr_cuda_kernels::optimizer::quantized as ir;
use tnsr_training::quantized::{MomentKind, QuantizedMoments};

struct Slot {
    codec: Option<Arc<MomentCodec>>,
    current: PackedMoment,
    next: PackedMoment,
}

impl Slot {
    fn codec(&self) -> Result<&Arc<MomentCodec>> {
        self.codec
            .as_ref()
            .context("fused AdamW has no separate moment codec")
    }

    fn encode(&mut self, values: &CudaView<'_, f32>) -> Result<()> {
        self.codec
            .as_ref()
            .context("missing staged codec")?
            .encode(values, &mut self.next)
    }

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
        fused: bool,
    ) -> Result<Vec<Self>> {
        let mut codecs = HashMap::new();
        let mut slot = |len, kind, direct: bool| -> Result<Slot> {
            if direct {
                return Ok(Slot {
                    current: PackedMoment::alloc(stream, len, kind)?,
                    next: PackedMoment::alloc(stream, len, kind)?,
                    codec: None,
                });
            }
            let key = (len, kind == MomentKind::Second);
            if let std::collections::hash_map::Entry::Vacant(entry) = codecs.entry(key) {
                entry.insert(Arc::new(MomentCodec::new(stream.clone(), len, kind)?));
            }
            let codec = codecs[&key].clone();
            Ok(Slot {
                current: codec.alloc()?,
                next: codec.alloc()?,
                codec: Some(codec),
            })
        };
        parameters
            .iter()
            .map(|p| {
                let len = p.range.len();
                Ok(Self {
                    first: slot(len, MomentKind::First, fused && p.muon_shape.is_none())?,
                    second: p
                        .muon_shape
                        .is_none()
                        .then(|| slot(len, MomentKind::Second, fused))
                        .transpose()?,
                    len,
                })
            })
            .collect()
    }

    pub(super) fn fused(&self) -> bool {
        self.first.codec.is_none()
    }

    pub(super) fn update(
        &mut self,
        function: &CudaFunction,
        weight: &CudaSlice<f32>,
        gradient: &CudaView<'_, f32>,
        settings: &CudaSlice<f32>,
        next: &mut CudaSlice<f32>,
        health: &mut CudaViewMut<'_, f32>,
    ) -> Result<()> {
        let blocks = self.len.div_ceil(ir::BLOCK);
        let m = &mut self.first;
        let v = self
            .second
            .as_mut()
            .context("missing fused AdamW variance")?;
        ensure!(
            weight.len() == self.len
                && gradient.len() == self.len
                && next.len() == self.len
                && settings.len() == 10
                && health.len() == blocks,
            "invalid fused AdamW buffer extents"
        );
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks)?, 1, 1),
            block_dim: (u32::try_from(ir::THREADS)?, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = weight.stream().launch_builder(function);
        launch
            .arg(weight)
            .arg(gradient)
            .arg(&m.current.words)
            .arg(&m.current.scales)
            .arg(&v.current.words)
            .arg(&v.current.scales)
            .arg(settings)
            .arg(next)
            .arg(&mut m.next.words)
            .arg(&mut m.next.scales)
            .arg(&mut v.next.words)
            .arg(&mut v.next.scales)
            .arg(health);
        // SAFETY: the owner compiles this function for exactly self.len and
        // owns all allocations on the same stream. Both slots are created or
        // restored with checked extents and zero tail padding. Each full warp
        // writes one disjoint block of unpublished outputs and a health flag.
        unsafe { launch.launch(config) }.context("launch fused packed AdamW")?;
        Ok(())
    }

    pub(super) fn decode(
        &self,
        first: &mut CudaSlice<f32>,
        second: &mut CudaSlice<f32>,
    ) -> Result<usize> {
        self.first
            .codec()?
            .decode(&self.first.current, &mut first.slice_mut(..self.len))?;
        if let Some(v) = &self.second {
            v.codec()?
                .decode(&v.current, &mut second.slice_mut(..self.len))?;
        }
        Ok(1 + usize::from(self.second.is_some()))
    }

    pub(super) fn encode(
        &mut self,
        first: &CudaSlice<f32>,
        second: &CudaSlice<f32>,
    ) -> Result<usize> {
        self.first.encode(&first.slice(..self.len))?;
        if let Some(v) = &mut self.second {
            v.encode(&second.slice(..self.len))?;
        }
        Ok(1 + usize::from(self.second.is_some()))
    }

    pub(super) fn enqueue_check(
        &self,
        health: &mut CudaSlice<f32>,
        offset: usize,
    ) -> Result<usize> {
        if self.fused() {
            return Ok(0);
        }
        self.first
            .codec()?
            .enqueue_check(&self.first.next, &mut health.slice_mut(offset..offset + 1))?;
        if let Some(v) = &self.second {
            v.codec()?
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
            entry.first.next =
                PackedMoment::upload(&self.stream, entry.len, MomentKind::First, state.first())?;
            match (&mut entry.second, state.second()) {
                (Some(v), Some(src)) => {
                    v.next = PackedMoment::upload(&self.stream, entry.len, MomentKind::Second, src)?
                }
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
