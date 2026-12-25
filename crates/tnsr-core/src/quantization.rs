//! Weight-only numerical contract shared by training and inference export.
//! Codes use FP32 scales for rounding and stored FP16 scales for reconstruction.
use anyhow::{Context, Result, ensure};
use half::f16;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WeightFormat {
    F32,
    Q4_0,
    Q8_0,
}

impl std::str::FromStr for WeightFormat {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "f32" => Ok(Self::F32),
            "q4_0" => Ok(Self::Q4_0),
            "q8_0" => Ok(Self::Q8_0),
            _ => anyhow::bail!("expected f32, q4_0 or q8_0, got {value:?}"),
        }
    }
}

/// A tied token table uses the same encoding for lookup and projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightPolicy {
    pub matrices: WeightFormat,
    pub embedding: WeightFormat,
}

impl WeightPolicy {
    pub const F32: Self = Self {
        matrices: WeightFormat::F32,
        embedding: WeightFormat::F32,
    };

    /// Requested matrix format before checking storage eligibility.
    pub fn requested(&self, name: &str) -> WeightFormat {
        if name == "token.weight" {
            self.embedding
        } else {
            self.matrices
        }
    }

    /// Keep vectors and incomplete rows dense. Never form a block across rows.
    pub fn for_tensor(&self, name: &str, shape: &[usize]) -> WeightFormat {
        match shape {
            [rows, width] if *rows > 0 && *width > 0 && width.is_multiple_of(32) => {
                self.requested(name)
            }
            _ => WeightFormat::F32,
        }
    }
}

/// Number of completed optimizer updates before simulated rounding begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QatSchedule {
    pub policy: WeightPolicy,
    pub start_step: usize,
}

impl QatSchedule {
    pub fn at(self, completed_steps: usize) -> WeightPolicy {
        if completed_steps < self.start_step {
            WeightPolicy::F32
        } else {
            self.policy
        }
    }
}

/// Return the stored scale and signed codes in logical column order.
/// Q4_0 packing adds eight and pairs the lower and upper 16 columns.
pub fn quantize_block(values: &[f32; 32], format: WeightFormat) -> Result<(f16, [i8; 32])> {
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "nonfinite {format:?} input"
    );
    // Q4_0 uses the first signed extremum, including ties and signed zeros.
    let mut peak = values[0];
    for &x in &values[1..] {
        if x.abs() > peak.abs() {
            peak = x;
        }
    }
    let d = match format {
        WeightFormat::Q4_0 => peak / -8.,
        WeightFormat::Q8_0 => peak.abs() / 127.,
        WeightFormat::F32 => anyhow::bail!("FP32 has no block encoding"),
    };
    let scale = f16::from_f32(d);
    ensure!(
        scale.is_finite() && (peak == 0. || scale != f16::ZERO),
        "{format:?} scale out of FP16 range"
    );
    let inverse = if peak == 0. { 0. } else { d.recip() };
    let codes = if format == WeightFormat::Q4_0 {
        // GGML adds 8.5 then truncates, saturating opposite-sign ties.
        values.map(|x| (x * inverse + 8.5).clamp(0., 15.) as i8 - 8)
    } else {
        // Scale by the unrounded reciprocal, with ties away from zero.
        values.map(|x| (x * inverse).round() as i8)
    };
    Ok((scale, codes))
}

/// Simulate export and dequantization, retaining FP32 storage and row order.
pub fn fake_quantize(values: &[f32], width: usize, format: WeightFormat) -> Result<Vec<f32>> {
    let mut output = Vec::new();
    output.try_reserve_exact(values.len())?;
    output.resize(values.len(), 0.);
    simulate_into(values, &mut output, width, format)?;
    Ok(output)
}

pub(crate) fn simulate_into<D: num_traits::Float>(
    input: &[D],
    output: &mut [D],
    width: usize,
    format: WeightFormat,
) -> Result<()> {
    ensure!(
        width > 0
            && !input.is_empty()
            && input.len() == output.len()
            && input.len().is_multiple_of(width),
        "incomplete fake quantization rows"
    );
    if format == WeightFormat::F32 {
        output.copy_from_slice(input);
        return Ok(());
    }
    ensure!(
        width.is_multiple_of(32),
        "expected complete 32-weight blocks per row"
    );
    for (i, (src, dst)) in input
        .as_chunks::<32>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<32>().0)
        .enumerate()
    {
        let mut values = [0.; 32];
        for (x, v) in src.iter().zip(&mut values) {
            *v = x.to_f32().context("invalid FP32 weight")?;
        }
        let (scale, codes) =
            quantize_block(&values, format).with_context(|| format!("quantize block {i}"))?;
        for (y, code) in dst.iter_mut().zip(codes) {
            *y = D::from(scale.to_f32() * f32::from(code))
                .context("invalid reconstructed weight")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
