//! Weight-only fake quantization. Launch one 32-thread CTA per complete
//! block of 32 FP32 weights. The input and output are contiguous matrices.
use crate::tensor::{ReduceOp, UnaryOp};
use crate::tile::{
    Block, DType, Dim, Expr, KernelParam, ScalarBinaryOp as Op, ScalarBuilder, ScalarExpr as E,
    ScalarMemory, ScalarPredicate, ScalarRounding, TileIR, TileVar,
};
use anyhow::{Result, ensure};
use tnsr_core::quantization::WeightFormat;

pub const THREADS: usize = 32;

fn equal(lhs: impl Into<E>, rhs: impl Into<E>) -> ScalarPredicate {
    ScalarPredicate::Equal {
        lhs: lhs.into(),
        rhs: rhs.into(),
    }
}

/// Q4_0 uses the sign of the first absolute maximum. Give each candidate
/// a unique priority 31 - lane by summing the unset bits of the lane index.
fn signed_peak(b: &mut ScalarBuilder, x: TileVar, abs: TileVar, peak: TileVar) -> TileVar {
    let mut priority = E::Constant(0.);
    for mask in [1_u8, 2, 4, 8, 16] {
        let unset = ScalarPredicate::IndexLt {
            lhs: Expr::BitAnd(Box::new(Expr::ThreadIdx(Dim::X)), u64::from(mask)),
            rhs: Expr::Const(1),
        };
        let bit = E::select(unset, E::Constant(f32::from(mask)), E::Constant(0.));
        priority = E::binary(Op::AddRn, priority, bit);
    }
    let rank = b.value(E::select(equal(abs, peak), priority, E::Constant(-1.)));
    let first = b.warp_all_reduce(rank, ReduceOp::Max);
    // Max against -inf preserves the winning value, even for negative zero.
    let winner = b.value(E::select(
        equal(rank, first),
        x,
        E::Constant(f32::NEG_INFINITY),
    ));
    b.warp_all_reduce(winner, ReduceOp::Max)
}

/// Simulate the core block codec. A nonfinite weight or unrepresentable
/// scale poisons the entire block with NaNs for the caller's health check.
pub fn fake_quantize(shape: &[usize], format: WeightFormat) -> Result<TileIR> {
    let len = crate::extent(shape)?;
    ensure!(
        matches!(shape, [_, width] if width.is_multiple_of(THREADS)),
        "fake quantization requires complete 32-weight blocks per matrix row"
    );
    ensure!(
        i32::try_from(len / THREADS).is_ok(),
        "fake quantization grid overflow"
    );
    let (name, divisor) = match format {
        WeightFormat::Q4_0 => ("fake_quantize_q4_0", -8.),
        WeightFormat::Q8_0 => ("fake_quantize_q8_0", 127.),
        WeightFormat::F32 => anyhow::bail!("FP32 needs no fake quantization kernel"),
    };
    let mut b = ScalarBuilder::default();
    let index = Expr::BlockIdx(Dim::X) * THREADS + Expr::ThreadIdx(Dim::X);
    let x = b.load(ScalarMemory::Global("weights".into()), index.clone());
    // Max ignores a single NaN, so check all lanes separately.
    let invalid = b.value(E::binary(Op::SubRn, x, x));
    let invalid = b.warp_all_reduce(invalid, ReduceOp::Sum);
    let abs = b.value(E::binary(Op::Max, x, E::unary(UnaryOp::Neg, x)));
    let peak = b.warp_all_reduce(abs, ReduceOp::Max);
    let extremum = if format == WeightFormat::Q4_0 {
        signed_peak(&mut b, x, abs, peak)
    } else {
        peak
    };
    let d = b.value(E::binary(Op::DivRn, extremum, E::Constant(divisor)));
    let scale = b.round(d, ScalarRounding::F16);

    // Code selection uses two distinct FP32 divisions, then an FP32
    // multiplication. Only reconstruction uses the rounded binary16 scale.
    let zero = || E::Constant(0.);
    let denominator = E::select(equal(d, zero()), E::Constant(1.), d);
    let inverse = b.value(E::binary(Op::DivRn, E::Constant(1.), denominator));
    let scaled = b.value(E::binary(Op::MulRn, x, inverse));
    let code = if format == WeightFormat::Q4_0 {
        let biased = E::binary(Op::AddRn, scaled, E::Constant(8.5));
        let lo = E::binary(Op::Max, biased, zero());
        let hi = E::binary(Op::Max, E::unary(UnaryOp::Neg, lo), E::Constant(-15.));
        let clipped = b.value(E::unary(UnaryOp::Neg, hi));
        let nibble = b.round(clipped, ScalarRounding::Trunc);
        E::binary(Op::SubRn, nibble, E::Constant(8.))
    } else {
        let byte = b.round(scaled, ScalarRounding::NearestAway);
        // Reconstructing an integer code always produces positive zero.
        E::select(equal(byte, zero()), zero(), byte)
    };
    let reconstructed = E::binary(Op::MulRn, scale, code);
    let invalid_scale = E::binary(Op::SubRn, scale, scale);
    let errors = E::binary(Op::AddRn, invalid, invalid_scale);
    let underflow = E::select(equal(scale, zero()), peak, zero());
    let valid = equal(E::binary(Op::AddRn, errors, underflow), zero());
    let output = b.value(E::select(valid, reconstructed, E::Constant(f32::NAN)));
    b.store(ScalarMemory::Global("output".into()), index, output);
    Ok(TileIR {
        kernel_name: name.into(),
        params: vec![
            KernelParam {
                name: "weights".into(),
                dtype: DType::F32,
                is_input: true,
            },
            KernelParam {
                name: "output".into(),
                dtype: DType::F32,
                is_input: false,
            },
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: 0,
    })
}

#[cfg(test)]
mod tests;
