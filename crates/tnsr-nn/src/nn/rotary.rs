//! Differentiable normalization and split-half rotary positions.
use crate::tensor::TensorExpr;
use anyhow::{Context, Result, ensure};

type Tensor = TensorExpr<f32>;

/// RMS normalization with learned scale over the last dimension.
pub fn rms_norm(x: Tensor, scale: impl Into<Tensor>, epsilon: f32) -> Result<Tensor> {
    let scale = scale.into();
    let width = *x
        .shape()
        .last()
        .context("RMSNorm requires a feature axis")?;
    ensure!(
        width > 0 && scale.shape() == &[width],
        "invalid RMSNorm scale for width {width}"
    );
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "invalid RMSNorm epsilon"
    );
    let axis = x.shape().len() - 1;
    let mean_square = (x.clone() * x.clone()).reduce_mean(axis);
    // Compute just one inverse root per row before broadcasting.
    let inv = ((mean_square + epsilon).log() * -0.5).exp();
    Ok(x * inv * scale)
}

/// Shared sine and cosine tables for queries and keys at absolute positions.
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
}

impl RotaryEmbedding {
    pub fn new(sequence: usize, head_dim: usize, offset: usize, theta: f32) -> Result<Self> {
        ensure!(
            head_dim > 0 && head_dim.is_multiple_of(2),
            "RoPE requires an even, positive head width"
        );
        ensure!(theta.is_finite() && theta > 1., "invalid RoPE base");
        ensure!(sequence > 0, "empty RoPE sequence");
        let end = offset
            .checked_add(sequence)
            .context("RoPE position overflow")?;
        let half = head_dim / 2;
        let len = sequence.checked_mul(half).context("RoPE table overflow")?;
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        cos.try_reserve_exact(len)?;
        sin.try_reserve_exact(len)?;
        let frequencies: Vec<_> = (0..half)
            .map(|i| f64::from(theta).powf(-(i as f64) / half as f64))
            .collect();
        for pos in offset..end {
            for &freq in &frequencies {
                let (s, c) = (pos as f64 * freq).sin_cos();
                sin.push(s as f32);
                cos.push(c as f32);
            }
        }
        let shape = vec![1, 1, sequence, half];
        Ok(Self {
            cos: Tensor::constant(cos, shape.clone()),
            sin: Tensor::constant(sin, shape),
        })
    }

    /// Rotate [batch, heads, sequence, head_dim] along the last dimension.
    pub fn apply(&self, x: Tensor) -> Result<Tensor> {
        let half = self.cos.shape()[3];
        ensure!(
            x.shape().len() == 4 && x.shape()[2] == self.cos.shape()[2] && x.shape()[3] == 2 * half,
            "RoPE table does not match input {:?}",
            x.shape()
        );
        let left = x.clone().narrow(3, 0, half);
        let right = x.narrow(3, half, half);
        Ok(Tensor::concat(
            &[
                left.clone() * self.cos.clone() - right.clone() * self.sin.clone(),
                left * self.sin.clone() + right * self.cos.clone(),
            ],
            3,
        ))
    }
}
