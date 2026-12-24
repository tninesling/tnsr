//! Matrix-only Muon reference and shared optimizer settings.
//!
//! The host routine favors straightforward arithmetic for small reference
//! cases. A backend can apply the same update directly to device buffers.

use crate::AdamGroup;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

/// Quintic Newton–Schulz coefficients, in order of degree 1, 3 and 5.
pub const COEFFICIENTS: [f32; 3] = [3.4445, -4.7750, 2.0315];
/// Added to the Frobenius norm before the first iteration.
pub const EPSILON: f32 = 1e-7;

/// Shared settings for hidden matrices in a hybrid Muon and AdamW optimizer.
/// Embeddings, output heads and vectors can stay in their AdamW groups.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MuonConfig {
    /// Nesterov momentum coefficient in [0, 1).
    pub momentum: f32,
    /// Number of quintic Newton–Schulz iterations (1 to 16).
    pub steps: usize,
    /// Multiplier on the matrix update only. Decay uses the base learning rate.
    pub lr_scale: f32,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            momentum: 0.95,
            steps: 5,
            lr_scale: 1.0,
        }
    }
}

impl MuonConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..1.0).contains(&self.momentum),
            "Muon momentum must be finite and in [0, 1)"
        );
        ensure!(
            (1..=16).contains(&self.steps),
            "Muon steps must be in 1..=16"
        );
        ensure!(
            self.lr_scale.is_finite() && self.lr_scale > 0.0,
            "Muon learning rate scale must be finite and positive"
        );
        Ok(())
    }

    /// Shape adjustment from Moonshot's [Muon study, Eq. 4](https://arxiv.org/abs/2502.16982).
    pub fn update_scale(&self, rows: usize, cols: usize) -> f32 {
        0.2 * (rows.max(cols) as f32).sqrt() * self.lr_scale
    }

    /// Update one row-major matrix and its unnormalized momentum buffer.
    ///
    /// Supply the same global gradient clipping factor as the AdamW groups.
    /// Only learning rate and weight decay from the validated group enter the
    /// update. A failure leaves both weights and velocity unchanged.
    pub fn step(
        &self,
        [rows, cols]: [usize; 2],
        weights: &mut [f32],
        gradients: &[f32],
        velocity: &mut [f32],
        group: &AdamGroup,
        clip_scale: f32,
    ) -> Result<()> {
        self.validate()?;
        group.validate()?;
        ensure!(
            (0.0..=1.0).contains(&clip_scale),
            "Muon gradient scale must be finite and in [0, 1]"
        );
        let len = rows
            .checked_mul(cols)
            .context("Muon matrix size overflow")?;
        ensure!(
            len > 0 && weights.len() == len && gradients.len() == len && velocity.len() == len,
            "expected {rows} × {cols} nonempty Muon weights, gradients and velocity"
        );
        let mut next_velocity = Vec::with_capacity(len);
        let mut x = vec![0.0; len];
        // Transposing tall inputs keeps the Gram matrix on the shorter side.
        let index = |i: usize| {
            if rows > cols {
                (i % cols) * rows + i / cols
            } else {
                i
            }
        };
        let mut squared = 0.0_f32;
        for (i, (&grad, &old)) in gradients.iter().zip(velocity.iter()).enumerate() {
            let g = grad * clip_scale;
            let v = self.momentum * old + g;
            let direction = g + self.momentum * v;
            next_velocity.push(v);
            x[index(i)] = direction;
            squared += direction * direction;
        }
        ensure!(squared.is_finite(), "nonfinite Muon direction or norm");
        let denom = squared.sqrt() + EPSILON;
        for value in &mut x {
            *value /= denom;
        }
        iterate(&mut x, rows.min(cols), rows.max(cols), self.steps);

        let decay = 1.0 - group.learning_rate * group.weight_decay;
        let scale = group.learning_rate * self.update_scale(rows, cols);
        // Stage the updated weights in the scratch buffer until every element
        // is known to be publishable.
        for (i, &w) in weights.iter().enumerate() {
            let value = &mut x[index(i)];
            *value = decay * w - scale * *value;
            ensure!(value.is_finite(), "nonfinite Muon weight at index {i}");
        }
        for (i, w) in weights.iter_mut().enumerate() {
            *w = x[index(i)];
        }
        velocity.copy_from_slice(&next_velocity);
        Ok(())
    }
}

/// On a wide matrix, form A = XXᵀ and X' = aX + (bA + cA²)X.
/// The two Gram buffers have at most as many elements as the checked input.
fn iterate(x: &mut [f32], rows: usize, cols: usize, steps: usize) {
    let [a, b, c] = COEFFICIENTS;
    let mut gram = vec![0.0; rows * rows];
    let mut poly = vec![0.0; rows * rows];
    let mut next = vec![0.0; x.len()];
    for _ in 0..steps {
        for (row, out) in x.chunks_exact(cols).zip(gram.chunks_exact_mut(rows)) {
            for (other, value) in x.chunks_exact(cols).zip(out) {
                *value = dot(row, other);
            }
        }
        for (row, out) in gram.chunks_exact(rows).zip(poly.chunks_exact_mut(rows)) {
            for ((other, &entry), value) in gram.chunks_exact(rows).zip(row).zip(out) {
                *value = b * entry + c * dot(row, other);
            }
        }
        for (dst, &src) in next.iter_mut().zip(x.iter()) {
            *dst = a * src;
        }
        for (row, out) in poly.chunks_exact(rows).zip(next.chunks_exact_mut(cols)) {
            for (&factor, source) in row.iter().zip(x.chunks_exact(cols)) {
                for (dst, &src) in out.iter_mut().zip(source) {
                    *dst += factor * src;
                }
            }
        }
        x.copy_from_slice(&next);
    }
}

fn dot(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter().zip(rhs).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests;
