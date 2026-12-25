//! CPU reference for a mixed FP8 linear layer. Primals use E4M3 and the
//! incoming gradient uses E5M2. Dot products and optimizer inputs are FP32.
//! These references also accept small matrices for testing individual steps.
mod scaling;
pub use scaling::{ScaleHistory, ScaleMetrics};

use anyhow::{Context, Result, ensure};
use tnsr_core::fp8::{
    Fp8Config, Fp8Format,
    Fp8Format::{E4M3, E5M2},
    Fp8Tensor,
};

fn pack(values: &[f32], rows: usize, cols: usize, format: Fp8Format) -> Result<Fp8Tensor> {
    Fp8Tensor::quantize(
        values,
        vec![rows, cols],
        Fp8Config::calibrate(format, values)?,
    )
}

fn product(a: &Fp8Tensor, b: &Fp8Tensor) -> Result<Vec<f32>> {
    let values = a.linear(b)?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite FP8 projection output"
    );
    Ok(values)
}

/// Compute Y = X Wᵀ with independent dynamic scales. X is `[M,K]` and
/// W is `[N,K]`, both row-major. The output is a row-major `[M,N]` matrix.
pub fn linear(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
    let input = pack(x, m, k, E4M3).context("FP8 input")?;
    let weight = pack(w, n, k, E4M3).context("FP8 weight")?;
    product(&input, &weight)
}

/// Compute the gradients (dX, dW) using the same primal values as [linear].
/// dY is row-major `[M,N]`. Recompute packs from the pre-update FP32 values.
pub fn backward(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let input = pack(x, m, k, E4M3).context("FP8 input")?;
    let weight = pack(w, n, k, E4M3).context("FP8 weight")?;
    let gradient = pack(dy, m, n, E5M2).context("FP8 upstream gradient")?;
    packed_backward(&input, &weight, &gradient)
}

// All matrices come from validated packed shapes or the corresponding output.
fn transpose<T: Copy>(values: &[T], rows: usize, cols: usize) -> Result<Vec<T>> {
    ensure!(
        rows.checked_mul(cols) == Some(values.len()),
        "FP8 transpose size mismatch"
    );
    let mut out = Vec::new();
    out.try_reserve_exact(values.len())?;
    for col in 0..cols {
        out.extend(values[col..].iter().step_by(cols).copied());
    }
    Ok(out)
}

fn transposed(t: &Fp8Tensor, rows: usize, cols: usize) -> Result<Fp8Tensor> {
    Fp8Tensor::from_bytes(
        transpose(t.bytes(), rows, cols)?,
        vec![cols, rows],
        t.config(),
    )
}

/// Reuse the forward FP8 codes and scales for both derivatives. Call once
/// per backward pass with the current dY. This also supports delayed scales
/// selected by [ScaleHistory] without advancing primal histories again.
pub fn packed_backward(
    x: &Fp8Tensor,
    w: &Fp8Tensor,
    dy: &Fp8Tensor,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let ([m, k], [n, width]) = (x.shape(), w.shape()) else {
        anyhow::bail!("FP8 backward requires matrix inputs")
    };
    ensure!(
        k == width && dy.shape() == [*m, *n],
        "FP8 backward shape mismatch"
    );
    ensure!(
        x.config().format() == E4M3 && w.config().format() == E4M3 && dy.config().format() == E5M2,
        "FP8 backward requires E4M3 primals and E5M2 upstream gradient"
    );
    // Autograd differentiates B = Wᵀ in X @ B. Keep the operand order
    // when applying scales to the FP32 accumulator, even before transposing.
    let dx = product(dy, &transposed(w, *n, *k)?).context("FP8 dX")?;
    let db = product(&transposed(x, *m, *k)?, &transposed(dy, *m, *n)?).context("FP8 dB")?;
    Ok((dx, transpose(&db, *k, *n)?))
}

#[cfg(test)]
mod tests;
