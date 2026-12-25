//! NVIDIA kernel builders. Inputs describe shapes, layouts and arithmetic.
//! Outputs are Tile IR. The CUDA backend owns graph selection, device
//! bindings, PTX compilation, launches and captured programs.
#![forbid(unsafe_code)]

use tensor::BinaryOp;
use tile::{Expr, ScalarBinaryOp, ScalarExpr};
use tnsr_core::tensor;
use tnsr_tile::tile;

pub mod attention;
pub mod decoder;
pub mod fp8;
pub mod fp8_conversion;
pub mod fp8_training;
pub mod linear;
pub mod mma;
pub mod norm;
pub mod optimizer;
pub mod quantization;
#[cfg(test)]
mod test_warp;

/// The tile expression language uses signed 64-bit element offsets.
fn extent(dims: &[usize]) -> anyhow::Result<usize> {
    let count = dims.iter().try_fold(1_usize, |n, &d| n.checked_mul(d));
    count
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .ok_or_else(|| anyhow::anyhow!("empty or overflowing kernel extent {dims:?}"))
}

fn index(n: usize) -> Expr {
    Expr::Const(n as i64)
}

fn math(op: BinaryOp, a: impl Into<ScalarExpr>, b: impl Into<ScalarExpr>) -> ScalarExpr {
    ScalarExpr::binary(ScalarBinaryOp::Arithmetic(op), a, b)
}
