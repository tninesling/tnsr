//! Scaled FP8 conversions for contiguous tensors. The same numerical
//! operation feeds either an FP32 graph or device-resident packed words.
use crate::tile::{
    Block, DType, Expr, KernelParam, ScalarBinaryOp as Op, ScalarBuilder, ScalarExpr as E,
    ScalarMemory, ScalarPredicate, ScalarRounding, Stmt, TileIR,
};
use anyhow::Result;
use tnsr_core::fp8::{Fp8Config, Fp8Format};

fn param(name: &str, dtype: DType, is_input: bool) -> KernelParam {
    KernelParam {
        name: name.into(),
        dtype,
        is_input,
    }
}

/// One lane per FP32 value. Preserve the divide, conversion and multiply
/// boundaries, including for subnormal inputs and non-power-of-two scales.
pub fn fake_quantize(shape: &[usize], config: Fp8Config) -> Result<TileIR> {
    let extent = crate::extent(shape)?;
    u32::try_from(extent)?;
    let index = crate::linear::linear();
    let mut b = ScalarBuilder::default();
    b.stmts.push(Stmt::BoundsCheck { extent });
    let x = b.load(ScalarMemory::Global("input".into()), index.clone());
    let scale = E::Constant(config.scale());
    let normalized = b.value(E::binary(Op::DivRn, x, scale.clone()));
    let rounded = b.round(normalized, ScalarRounding::Fp8(config.format()));
    let output = b.value(E::binary(Op::MulRn, rounded, scale));
    b.store(ScalarMemory::Global("output".into()), index, output);
    Ok(TileIR {
        kernel_name: "fake_fp8".into(),
        params: vec![
            param("input", DType::F32, true),
            param("output", DType::F32, false),
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: 0,
    })
}

/// One lane owns four bytes, including all padding in the final word.
/// A runtime scale allows the same kernel to pack recalibrated activations.
pub fn pack(len: usize, format: Fp8Format) -> Result<TileIR> {
    pack_mapped(len, format, DType::F32, |i| Ok(i.clone()))
}

/// Map each live logical lane before loading. Partial-word guards apply to
/// the logical index, so padding never touches the physical source.
pub(crate) fn pack_mapped(
    len: usize,
    format: Fp8Format,
    dtype: DType,
    offset: impl Fn(&Expr) -> Result<Expr>,
) -> Result<TileIR> {
    anyhow::ensure!(
        matches!(dtype, DType::F32 | DType::BF16),
        "invalid FP8 source storage"
    );
    let len = crate::extent(&[len])?;
    let words = len.div_ceil(4);
    u32::try_from(words)?;
    let word = crate::linear::linear();
    let mut b = ScalarBuilder::default();
    b.stmts.push(Stmt::BoundsCheck { extent: words });
    let scale = b.load(ScalarMemory::Global("scale".into()), Expr::Const(0));
    let values = [b.var(), b.var(), b.var(), b.var()];
    for (i, value) in values.iter().enumerate() {
        let index = word.clone() * 4_usize + Expr::Const(i64::try_from(i)?);
        let source = ScalarMemory::Global("input".into());
        let x = if i == 0 || len.is_multiple_of(4) {
            b.load(source, offset(&index)?)
        } else {
            let x = b.value(E::Constant(0.));
            b.when(
                ScalarPredicate::IndexLt {
                    lhs: index.clone(),
                    rhs: Expr::Const(i64::try_from(len)?),
                },
                |b| {
                    let incoming = b.load(source, offset(&index)?);
                    b.set(x, incoming);
                    Ok(())
                },
            )?;
            x
        };
        b.set(*value, E::binary(Op::DivRn, x, scale));
    }
    b.stmts.push(Stmt::StoreFp8x4 {
        target: "output".into(),
        index: word,
        values,
        e5m2: format == Fp8Format::E5M2,
    });
    Ok(TileIR {
        kernel_name: "pack_fp8".into(),
        params: vec![
            param("input", dtype, true),
            param("scale", DType::F32, true),
            param("output", DType::U32, false),
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: 0,
    })
}

mod calibration;
pub use calibration::CalibrationPass;
