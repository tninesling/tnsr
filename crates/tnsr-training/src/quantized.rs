//! Opt-in reference for blockwise 8-bit optimizer state.
//!
//! Each parameter starts a fresh block. The CPU reference temporarily expands
//! one parameter to f32 and publishes weights and compressed state together.
//! It does not change the resident optimizer's default precision.
use crate::{AdamGroup, AdamMoments, MuonConfig, resident::AdamUpdate};
use anyhow::{Result, ensure};

pub const BLOCK_SIZE: usize = 256;

/// First moments (including Muon velocity) are signed. Variances are unsigned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MomentKind {
    First,
    Second,
}

impl MomentKind {
    fn limit(self) -> f32 {
        match self {
            Self::First => 127.,
            Self::Second => 255.,
        }
    }

    fn code(self, x: f32, scale: f32) -> u8 {
        if x == 0. {
            return 0;
        }
        let q = (x / scale).round_ties_even();
        match self {
            Self::First => (q.clamp(-127., 127.) as i8).to_le_bytes()[0],
            // Avoid a nonzero momentum divided only by epsilon on the next
            // zero-gradient step. A small positive variance must stay positive.
            Self::Second => q.clamp(1., 255.) as u8,
        }
    }

    fn value(self, byte: u8) -> f32 {
        match self {
            Self::First => f32::from(i8::from_le_bytes([byte])),
            Self::Second => f32::from(byte),
        }
    }
}

/// Four codes per u32, first code in the low byte, unused tail bytes zero.
/// The f32 scale is the block maximum magnitude divided by 127 or 255.
/// All-zero blocks have zero scale and zero codes.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedMoment {
    kind: MomentKind,
    len: usize,
    words: Vec<u32>,
    scales: Vec<f32>,
}

impl QuantizedMoment {
    pub fn kind(&self) -> MomentKind {
        self.kind
    }
    pub fn element_count(&self) -> usize {
        self.len
    }
    pub fn encode(kind: MomentKind, values: &[f32]) -> Result<Self> {
        ensure!(!values.is_empty(), "empty moment");
        let mut words = Vec::with_capacity(values.len().div_ceil(4));
        let mut scales = Vec::with_capacity(values.len().div_ceil(BLOCK_SIZE));
        for block in values.chunks(BLOCK_SIZE) {
            let mut peak = 0_f32;
            for &v in block {
                ensure!(v.is_finite(), "nonfinite moment");
                ensure!(kind == MomentKind::First || v >= 0., "negative variance");
                peak = peak.max(v.abs());
            }
            let scale = peak / kind.limit();
            ensure!(peak == 0. || scale > 0., "moment scale underflow");
            scales.push(scale);
            for chunk in block.chunks(4) {
                let mut codes = [0; 4];
                for (byte, &value) in codes.iter_mut().zip(chunk) {
                    *byte = kind.code(value, scale);
                }
                words.push(u32::from_le_bytes(codes));
            }
        }
        Self::from_parts(kind, values.len(), words, scales)
    }

    /// Restore the exact packed representation without a second rounding pass.
    pub fn from_parts(
        kind: MomentKind,
        len: usize,
        words: Vec<u32>,
        scales: Vec<f32>,
    ) -> Result<Self> {
        ensure!(
            len > 0 && words.len() == len.div_ceil(4) && scales.len() == len.div_ceil(BLOCK_SIZE),
            "invalid packed moment length"
        );
        for (block, &scale) in words.chunks(BLOCK_SIZE / 4).zip(&scales) {
            ensure!(scale.is_finite() && scale >= 0., "invalid moment scale");
            for byte in block.iter().flat_map(|word| word.to_le_bytes()) {
                ensure!(scale > 0. || byte == 0, "nonzero code with zero scale");
                ensure!(
                    kind != MomentKind::First || byte != 128,
                    "reserved signed code"
                );
                ensure!((kind.value(byte) * scale).is_finite(), "moment overflow");
            }
        }
        if !len.is_multiple_of(4) {
            ensure!(words[len / 4] >> (8 * (len % 4)) == 0, "nonzero padding");
        }
        Ok(Self {
            kind,
            len,
            words,
            scales,
        })
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Payload only, excluding host descriptors and allocator alignment.
    pub fn storage_bytes(&self) -> usize {
        (self.words.len() + self.scales.len()) * 4
    }

    pub fn decode(&self) -> Vec<f32> {
        self.words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(self.len)
            .enumerate()
            .map(|(i, b)| self.kind.value(b) * self.scales[i / BLOCK_SIZE])
            .collect()
    }
}

/// One parameter's moments. Muon uses only the first field.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedMoments {
    first: QuantizedMoment,
    second: Option<QuantizedMoment>,
}

impl QuantizedMoments {
    pub fn encode(m: &AdamMoments) -> Result<Self> {
        let first = QuantizedMoment::encode(MomentKind::First, &m.first)?;
        let second = if m.second.is_empty() {
            None
        } else {
            ensure!(m.second.len() == m.first.len(), "moment lengths differ");
            Some(QuantizedMoment::encode(MomentKind::Second, &m.second)?)
        };
        Self::from_parts(first, second)
    }

    /// Reassemble checked packed payloads without changing any code or scale.
    pub fn from_parts(first: QuantizedMoment, second: Option<QuantizedMoment>) -> Result<Self> {
        ensure!(
            first.kind == MomentKind::First
                && second
                    .as_ref()
                    .is_none_or(|s| { s.kind == MomentKind::Second && first.len == s.len }),
            "invalid optimizer moment layout"
        );
        Ok(Self { first, second })
    }

    pub fn first(&self) -> &QuantizedMoment {
        &self.first
    }

    pub fn second(&self) -> Option<&QuantizedMoment> {
        self.second.as_ref()
    }

    pub fn decode(&self) -> AdamMoments {
        AdamMoments {
            first: self.first.decode(),
            second: self
                .second
                .as_ref()
                .map(QuantizedMoment::decode)
                .unwrap_or_default(),
        }
    }

    /// Apply the resident AdamW equations using the *new* f32 moments before
    /// compressing them for the next step. The update carries global clipping.
    pub fn adamw_step(
        &mut self,
        weights: &mut [f32],
        gradients: &[f32],
        group: &AdamGroup,
        update: &AdamUpdate,
    ) -> Result<()> {
        group.validate()?;
        ensure!(
            self.second.is_some()
                && weights.len() == self.first.len
                && gradients.len() == weights.len(),
            "AdamW moment layout mismatch"
        );
        let [lr, b1, b2, a1, a2, c1, c2, eps, decay, clip] = update.settings(group);
        ensure!((0.0..=1.0).contains(&clip), "invalid clip scale");
        let mut m = self.decode();
        let mut next = Vec::with_capacity(weights.len());
        for (i, (&w, &grad)) in weights.iter().zip(gradients).enumerate() {
            let g = grad * clip;
            let first = m.first[i] * b1 + g * a1;
            let second = m.second[i] * b2 + g * a2 * g;
            let delta = lr * (first / c1) / ((second / c2).sqrt() + eps);
            let value = (w - w * decay * lr) - delta;
            ensure!(value.is_finite(), "nonfinite AdamW weight at {i}");
            next.push(value);
            m.first[i] = first;
            m.second[i] = second;
        }
        *self = Self::encode(&m)?;
        weights.copy_from_slice(&next);
        Ok(())
    }

    /// Retain only compressed momentum between full-precision Muon updates.
    pub fn muon_step(
        &mut self,
        shape: [usize; 2],
        weights: &mut [f32],
        gradients: &[f32],
        group: &AdamGroup,
        clip_scale: f32,
        config: MuonConfig,
    ) -> Result<()> {
        ensure!(self.second.is_none(), "Muon has no second moment");
        let mut velocity = self.first.decode();
        let mut next = weights.to_vec();
        config.step(
            shape,
            &mut next,
            gradients,
            &mut velocity,
            group,
            clip_scale,
        )?;
        self.first = QuantizedMoment::encode(MomentKind::First, &velocity)?;
        weights.copy_from_slice(&next);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
