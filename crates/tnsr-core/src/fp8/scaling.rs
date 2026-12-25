use super::{Fp8Config, Fp8Format, Fp8Tensor};
use anyhow::{Result, ensure};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::VecDeque;

/// Diagnostics for one tensor using the scale actually chosen for this call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleMetrics {
    pub config: Fp8Config,
    /// Largest magnitude in the current sample, before scaling.
    pub amax: f32,
    pub count: usize,
    /// Magnitudes strictly outside the representable range after division.
    /// Values that merely round to the maximum code are excluded.
    pub saturated: usize,
    /// Nonzero inputs encoding to either signed zero.
    pub rounded_to_zero: usize,
}

/// Per-operand scale state. Persist one history per logical tensor. A window
/// of zero selects current-sample calibration. Peak bits are stored oldest
/// first so serialization preserves subnormals and eviction order exactly.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ScaleHistory {
    format: Fp8Format,
    window: usize,
    peak_bits: VecDeque<u32>,
}

impl<'de> Deserialize<'de> for ScaleHistory {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            format: Fp8Format,
            window: usize,
            peak_bits: VecDeque<u32>,
        }
        let Fields {
            format,
            window,
            peak_bits,
        } = Fields::deserialize(deserializer)?;
        if peak_bits.len() > window || peak_bits.iter().any(|&bits| bits > f32::MAX.to_bits()) {
            return Err(serde::de::Error::custom("invalid FP8 peak history"));
        }
        Ok(Self {
            format,
            window,
            peak_bits,
        })
    }
}

impl ScaleHistory {
    pub fn format(&self) -> Fp8Format {
        self.format
    }

    pub fn window(&self) -> usize {
        self.window
    }

    pub fn retained_peaks(&self) -> usize {
        self.peak_bits.len()
    }

    /// Fit the current sample independently on every call.
    pub fn dynamic(format: Fp8Format) -> Self {
        Self {
            format,
            window: 0,
            peak_bits: VecDeque::new(),
        }
    }

    /// Fit the first sample dynamically, then use the largest absolute peak
    /// from the previous `window` successful calls, excluding the current one.
    pub fn delayed(format: Fp8Format, window: usize) -> Result<Self> {
        ensure!(window > 0, "delayed FP8 scaling needs a positive window");
        Ok(Self {
            window,
            ..Self::dynamic(format)
        })
    }

    /// Quantize once, recording the observed peak only after successful packing.
    /// The resulting tensor retains its own scale and can safely be reused.
    pub fn quantize(
        &mut self,
        values: &[f32],
        shape: Vec<usize>,
    ) -> Result<(Fp8Tensor, ScaleMetrics)> {
        let mut amax = 0_f32;
        for &v in values {
            ensure!(v.is_finite(), "nonfinite FP8 calibration sample");
            amax = amax.max(v.abs());
        }
        // Nonnegative finite binary32 values are ordered by their raw bits.
        let peak = self
            .peak_bits
            .iter()
            .copied()
            .max()
            .map(f32::from_bits)
            .unwrap_or(amax);
        let config = Fp8Config::calibrate(self.format, &[peak])?;
        let packed = Fp8Tensor::quantize(values, shape, config)?;
        let mut metrics = ScaleMetrics {
            config,
            amax,
            count: values.len(),
            saturated: 0,
            rounded_to_zero: 0,
        };
        for (&v, &code) in values.iter().zip(packed.bytes()) {
            metrics.saturated += usize::from(v.abs() / config.scale() > self.format.max_finite());
            metrics.rounded_to_zero += usize::from(v != 0. && code & 0x7f == 0);
        }
        if self.window > 0 {
            if self.peak_bits.len() == self.window {
                self.peak_bits.pop_front();
            }
            self.peak_bits.push_back(amax.to_bits());
        }
        Ok((packed, metrics))
    }
}
