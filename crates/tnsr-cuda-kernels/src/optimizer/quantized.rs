//! Blockwise 8-bit state codec. One full warp processes 256 values.
//! Packed U32 buffers must be zeroed before encoding so tail bytes remain zero.
mod fused;
use crate::tensor::{ReduceOp, UnaryOp};
use crate::tile::{
    Block, DType, Dim, Expr, KernelParam, ScalarBinaryOp as Op, ScalarBuilder, ScalarExpr as E,
    ScalarMemory, ScalarPredicate, Stmt, TileIR, TileVar,
};
use anyhow::Result;
pub use fused::fused_adamw;
pub const BLOCK: usize = 256;
pub const THREADS: usize = 32;

fn param(name: &str, dtype: DType, is_input: bool) -> KernelParam {
    KernelParam {
        name: name.into(),
        dtype,
        is_input,
    }
}

fn offset(i: usize) -> Expr {
    Expr::BlockIdx(Dim::X) * BLOCK + Expr::ThreadIdx(Dim::X) + Expr::Const(1) * (i * THREADS)
}
fn inside(index: Expr, len: i64) -> ScalarPredicate {
    ScalarPredicate::IndexLt {
        lhs: index,
        rhs: Expr::Const(len),
    }
}
fn zero(x: TileVar) -> ScalarPredicate {
    ScalarPredicate::Equal {
        lhs: x.into(),
        rhs: E::Constant(0.),
    }
}
fn neg(x: impl Into<E>) -> E {
    E::unary(UnaryOp::Neg, x)
}
fn max(x: impl Into<E>, y: impl Into<E>) -> E {
    E::binary(Op::Max, x, y)
}

/// Emit a negative scale if a variance is negative, or input is nonfinite.
/// The caller must check scale validity before publishing the staged payload.
pub fn encode(len: usize, signed: bool) -> Result<TileIR> {
    let len = i64::try_from(crate::extent(&[len])?)?;
    let mut b = ScalarBuilder::default();
    let peak = b.value(E::Constant(0.));
    let errors = b.value(E::Constant(0.));
    let mut values = Vec::new();
    for i in 0..BLOCK / THREADS {
        let index = offset(i);
        let x = b.value(E::Constant(0.));
        b.when(inside(index.clone(), len), |b| {
            let incoming = b.load(ScalarMemory::Global("values".into()), index);
            b.set(x, incoming);
            Ok(())
        })?;
        b.set(peak, max(peak, max(x, neg(x))));
        // x-x is NaN for either infinity or NaN. A negative variance
        // contributes a positive error instead of silently rounding to zero.
        let check = if signed {
            x.into()
        } else {
            max(x, E::Constant(0.))
        };
        b.set(
            errors,
            E::binary(Op::AddRn, errors, E::binary(Op::SubRn, check, x)),
        );
        values.push(x);
    }
    let peak = b.warp_all_reduce(peak, ReduceOp::Max);
    let errors = b.warp_all_reduce(errors, ReduceOp::Sum);
    let limit = if signed { 127. } else { 255. };
    let scale = b.value(E::binary(Op::DivRn, peak, E::Constant(limit)));
    let denom = b.value(E::select(zero(scale), E::Constant(1.), scale));
    b.when(inside(Expr::ThreadIdx(Dim::X), 1), |b| {
        let invalid = E::Constant(-1.);
        let checked = b.value(E::select(
            zero(errors),
            E::select(
                zero(peak),
                E::Constant(0.),
                E::select(zero(scale), invalid.clone(), scale),
            ),
            invalid,
        ));
        b.store(
            ScalarMemory::Global("scales".into()),
            Expr::BlockIdx(Dim::X),
            checked,
        );
        Ok(())
    })?;
    store_codes(&mut b, len, signed, values, denom, "codes")?;
    Ok(TileIR {
        kernel_name: "quantize_moment".into(),
        params: vec![
            param("values", DType::F32, true),
            param("codes", DType::U32, false),
            param("scales", DType::F32, false),
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: 0,
    })
}

fn store_codes(
    b: &mut ScalarBuilder,
    len: i64,
    signed: bool,
    values: Vec<TileVar>,
    denom: TileVar,
    target: &str,
) -> Result<()> {
    let limit = if signed { 127. } else { 255. };
    for (i, x) in values.into_iter().enumerate() {
        let index = offset(i);
        b.when(inside(index.clone(), len), |b| {
            let q = E::binary(Op::DivRn, x, denom);
            let lower = if signed {
                E::Constant(-127.)
            } else {
                E::select(zero(x), E::Constant(0.), E::Constant(1.))
            };
            let value = b.value(neg(max(neg(max(q, lower)), E::Constant(-limit))));
            b.stmts.push(Stmt::StoreByte {
                target: target.into(),
                index,
                value,
            });
            Ok(())
        })?;
    }
    Ok(())
}

pub fn decode(len: usize, signed: bool) -> Result<TileIR> {
    let len = i64::try_from(crate::extent(&[len])?)?;
    let mut b = ScalarBuilder::default();
    let scale = b.load(
        ScalarMemory::Global("scales".into()),
        Expr::BlockIdx(Dim::X),
    );
    for i in 0..BLOCK / THREADS {
        let index = offset(i);
        b.when(inside(index.clone(), len), |b| {
            let dest = b.var();
            b.stmts.push(Stmt::LoadByte {
                source: "codes".into(),
                dest,
                index: index.clone(),
                signed,
            });
            let value = b.value(E::binary(Op::MulRn, dest, scale));
            b.store(ScalarMemory::Global("values".into()), index, value);
            Ok(())
        })?;
    }
    Ok(TileIR {
        kernel_name: "dequantize_moment".into(),
        params: vec![
            param("codes", DType::U32, true),
            param("scales", DType::F32, true),
            param("values", DType::F32, false),
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: 0,
    })
}
/// Launch a single full warp. One invalid scale spoils the flag. A flag
/// value other than zero (including NaN) rejects this entire moment.
pub fn check(len: usize, signed: bool) -> Result<TileIR> {
    let scales = crate::extent(&[len])?.div_ceil(BLOCK);
    let mut b = ScalarBuilder::default();
    let error = b.var();
    let bound = E::Constant(if signed { 127. } else { 255. });
    let count = i64::try_from(scales)?;
    b.fold(
        "scale_group".into(),
        Expr::Const(i64::try_from(scales.div_ceil(THREADS))?),
        vec![crate::tile::LoopCarry {
            var: error,
            initial: E::Constant(0.),
        }],
        |b, i| {
            let index = i * THREADS + Expr::ThreadIdx(Dim::X);
            b.when(inside(index.clone(), count), |b| {
                let x = b.load(ScalarMemory::Global("scales".into()), index);
                let hi = b.value(E::binary(Op::MulRn, x, bound));
                let bad = E::binary(Op::SubRn, max(hi, E::Constant(0.)), hi);
                b.set(error, E::binary(Op::AddRn, error, bad));
                Ok(())
            })
        },
    )?;
    let total = b.warp_reduce(error, ReduceOp::Sum);
    b.when(inside(Expr::ThreadIdx(Dim::X), 1), |b| {
        b.store(ScalarMemory::Global("flag".into()), Expr::Const(0), total);
        Ok(())
    })?;
    Ok(TileIR {
        kernel_name: "quantized_health".into(),
        params: vec![
            param("scales", DType::F32, true),
            param("flag", DType::F32, false),
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quantized_layouts() -> Result<()> {
        for signed in [true, false] {
            for len in [1, 255, 256, 257, 768 * 2048] {
                check(len, signed)?.validate_layouts()?;
                let mut ir = encode(len, signed)?;
                ir.validate_layouts()?;
                ir.params[1].is_input = true;
                assert!(ir.validate_layouts().is_err());
                let mut ir = decode(len, signed)?;
                ir.validate_layouts()?;
                ir.params[0].dtype = DType::F32;
                assert!(ir.validate_layouts().is_err());
            }
        }
        Ok(())
    }
}
