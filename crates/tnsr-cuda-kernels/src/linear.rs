//! Linear buffer conversions and f32 accumulation.
pub mod packed;
use crate::tile::{DType, Dim, Expr, TileIR, TileIRBuilder, ir::MatrixLayout};
use anyhow::{Result, ensure};

pub fn convert(source: DType, target: DType, len: usize, accumulate: bool) -> Result<TileIR> {
    crate::extent(&[len])?;
    ensure!(
        source != DType::U32 && target != DType::U32,
        "linear conversion requires floating point buffers"
    );
    ensure!(
        !accumulate || source == DType::F32 && target == DType::F32,
        "linear accumulation must be f32"
    );
    let mut b = TileIRBuilder::new();
    b.start_kernel("linear_cast");
    b.add_param("input", source, true);
    b.add_param("output", target, false);
    b.bounds_check(len);
    let index = Expr::Mul(
        Box::new(Expr::BlockIdx(Dim::X)),
        Box::new(Expr::BlockDim(Dim::X)),
    ) + Expr::ThreadIdx(Dim::X);
    let layout = MatrixLayout {
        rows: 1,
        cols: len,
        row_stride: len,
    };
    let value = b.alloc_register(DType::F32, 1, 1);
    b.load_global_predicated(
        value,
        "input",
        index.clone(),
        Expr::Const(0),
        index.clone(),
        layout,
    );
    let result = if accumulate {
        let old = b.alloc_register(DType::F32, 1, 1);
        b.load_global_predicated(
            old,
            "output",
            index.clone(),
            Expr::Const(0),
            index.clone(),
            layout,
        );
        let sum = b.alloc_register(DType::F32, 1, 1);
        b.add(sum, old, value);
        sum
    } else {
        value
    };
    b.store_global_predicated("output", result, Expr::Const(0), index, layout);
    Ok(b.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn linear_conversion_preserves_storage_and_checks_accumulation() -> Result<()> {
        let ir = convert(DType::BF16, DType::F32, 513, false)?;
        ir.validate_layouts()?;
        assert_eq!(ir.params[0].dtype, DType::BF16);
        assert_eq!(ir.params[1].dtype, DType::F32);
        convert(DType::F32, DType::F32, 513, true)?.validate_layouts()?;
        assert!(convert(DType::F32, DType::BF16, 513, true).is_err());
        assert!(convert(DType::U32, DType::F32, 10, false).is_err());
        assert!(convert(DType::F32, DType::F32, 0, false).is_err());
        Ok(())
    }
}
