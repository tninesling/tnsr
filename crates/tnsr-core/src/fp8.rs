//! Scaled FP8 storage and CPU reference arithmetic. A tensor has one
//! dequantization scale. FP8 codes represent values divided by this scale.
mod scaling;
pub use scaling::{ScaleHistory, ScaleMetrics};

use crate::tensor::Shape;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Deserializer, Serialize};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Fp8Format {
    /// Finite E4M3, with one NaN encoding per sign and no infinities.
    E4M3,
    /// IEEE-style E5M2, including infinity and NaN encodings.
    E5M2,
}

impl Fp8Format {
    pub const fn max_finite(self) -> f32 {
        match self {
            Self::E4M3 => 448.,
            Self::E5M2 => 57_344.,
        }
    }

    /// Fraction bits, exponent bias, smallest subnormal and largest positive code.
    const fn layout(self) -> (u32, u32, f32, u8) {
        match self {
            Self::E4M3 => (3, 7, 1. / 512., 0x7e),
            Self::E5M2 => (2, 15, 1. / 65_536., 0x7b),
        }
    }

    /// Round directly from FP32 to nearest, with halfway ties to even.
    /// Overflow and infinities saturate. Preserve the sign of zero and NaN.
    pub fn encode(self, value: f32) -> u8 {
        let sign = if value.is_sign_negative() { 0x80 } else { 0 };
        let (fraction, bias, step, last) = self.layout();
        let x = value.abs();
        if x.is_nan() {
            return sign | 0x7f;
        }
        if x >= self.max_finite() {
            return sign | last;
        }
        let bits = x.to_bits();
        if bits >> 23 < 128 - bias {
            // The quotient is in [0, 2^fraction). Rounding can carry into
            // the smallest normal. The power-of-two division is exact.
            return sign | (x / step).round_ties_even() as u8;
        }
        // Rebase the exponent, then drop the low fraction bits. Add half
        // an ulp minus one, plus the retained low bit to break exact ties.
        let rebased = bits - ((127 - bias) << 23);
        let shift = 23 - fraction;
        let odd = (rebased >> shift) & 1;
        let rounded = (rebased + (1 << (shift - 1)) - 1 + odd) >> shift;
        // The maximum-finite check bounds the rounded code to seven bits.
        sign | rounded as u8
    }

    /// Widen an FP8 bit pattern exactly, including E5M2 infinities.
    pub fn decode(self, byte: u8) -> f32 {
        let (fraction, bias, step, last) = self.layout();
        let code = byte & 0x7f;
        let magnitude = if code > last {
            if self == Self::E5M2 && code == 0x7c {
                f32::INFINITY
            } else {
                f32::NAN
            }
        } else if code >> fraction == 0 {
            f32::from(code) * step
        } else {
            f32::from_bits((u32::from(code) << (23 - fraction)) + ((127 - bias) << 23))
        };
        if byte & 0x80 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }
}

/// A fixed per-tensor FP8 format and dequantization scale.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Fp8Config {
    format: Fp8Format,
    scale: f32,
}

impl<'de> Deserialize<'de> for Fp8Config {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            format: Fp8Format,
            scale: f32,
        }
        let Fields { format, scale } = Fields::deserialize(deserializer)?;
        Self::new(format, scale).map_err(serde::de::Error::custom)
    }
}

impl Fp8Config {
    pub fn new(format: Fp8Format, scale: f32) -> Result<Self> {
        ensure!(
            scale.is_finite() && scale > 0.,
            "expected a finite positive FP8 scale"
        );
        Ok(Self { format, scale })
    }

    /// Fit one scale to the absolute maximum of a finite, nonempty sample.
    /// All-zero samples use unit scale. Clamp at the limits of FP32 so the
    /// scale stays positive and reconstruction of the peak stays finite.
    pub fn calibrate(format: Fp8Format, values: &[f32]) -> Result<Self> {
        ensure!(!values.is_empty(), "empty FP8 calibration sample");
        let mut peak = 0_f32;
        for &x in values {
            ensure!(x.is_finite(), "nonfinite FP8 calibration sample");
            peak = peak.max(x.abs());
        }
        let mut scale = if peak == 0. {
            1.
        } else {
            (peak / format.max_finite()).max(f32::from_bits(1))
        };
        if !(scale * format.max_finite()).is_finite() {
            scale = scale.next_down();
        }
        Self::new(format, scale)
    }

    pub const fn format(self) -> Fp8Format {
        self.format
    }

    pub const fn scale(self) -> f32 {
        self.scale
    }

    fn encode(self, value: f32) -> u8 {
        self.format.encode(value / self.scale)
    }

    /// Simulate storage and reconstruction, using the same scale in both directions.
    pub fn round(self, value: f32) -> f32 {
        self.format.decode(self.encode(value)) * self.scale
    }
}

/// Contiguous, row-major FP8 storage. Clones share the immutable payload.
#[derive(Clone, Debug)]
pub struct Fp8Tensor {
    bytes: Arc<Vec<u8>>,
    shape: Shape,
    config: Fp8Config,
}

impl Fp8Tensor {
    fn validate(shape: &[usize], len: usize) -> Result<()> {
        let count = shape
            .iter()
            .try_fold(1_usize, |n, &d| n.checked_mul(d))
            .context("FP8 tensor extent overflow")?;
        ensure!(
            len > 0 && count == len,
            "invalid FP8 length {len} for shape {shape:?}"
        );
        Ok(())
    }

    pub fn quantize(values: &[f32], shape: Shape, config: Fp8Config) -> Result<Self> {
        Self::validate(&shape, values.len())?;
        let bytes = values.iter().map(|&x| config.encode(x)).collect();
        Ok(Self {
            bytes: Arc::new(bytes),
            shape,
            config,
        })
    }

    /// Import raw FP8 codes, retaining all bit patterns.
    pub fn from_bytes(bytes: Vec<u8>, shape: Shape, config: Fp8Config) -> Result<Self> {
        Self::validate(&shape, bytes.len())?;
        Ok(Self {
            bytes: Arc::new(bytes),
            shape,
            config,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn config(&self) -> Fp8Config {
        self.config
    }

    pub fn dequantize(&self) -> Vec<f32> {
        self.bytes
            .iter()
            .map(|&x| self.config.format.decode(x) * self.config.scale)
            .collect()
    }

    /// Reference `[M,K]` times `[N,K]` transposed. Accumulate decoded codes in
    /// FP32 and apply the input scale followed by the weight scale once per dot.
    pub fn linear(&self, weights: &Self) -> Result<Vec<f32>> {
        let ([m, k], [n, width]) = (self.shape(), weights.shape()) else {
            anyhow::bail!("FP8 linear requires two matrices")
        };
        ensure!(k == width, "FP8 linear width mismatch ({k} vs {width})");
        let mut out = Vec::new();
        out.try_reserve_exact(m.checked_mul(*n).context("FP8 linear extent overflow")?)?;
        for row in self.bytes.chunks_exact(*k) {
            for projection in weights.bytes.chunks_exact(*k) {
                let mut sum = 0_f32;
                for (&a, &b) in row.iter().zip(projection) {
                    sum += self.config.format.decode(a) * weights.config.format.decode(b);
                }
                out.push(sum * self.config.scale * weights.config.scale);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod graph_tests;
