//! Linear buffer conversions and f32 accumulation.
pub mod packed;
use crate::tile::{DType, Dim, Expr, TileIR, TileIRBuilder, TileVar, ir::MatrixLayout};
use anyhow::{Result, ensure};

pub(crate) fn linear() -> Expr {
    Expr::Mul(
        Box::new(Expr::BlockIdx(Dim::X)),
        Box::new(Expr::BlockDim(Dim::X)),
    ) + Expr::ThreadIdx(Dim::X)
}
pub(crate) fn reg(b: &mut TileIRBuilder) -> TileVar {
    b.alloc_register(DType::F32, 1, 1)
}

pub(crate) fn layout(len: usize) -> MatrixLayout {
    MatrixLayout {
        rows: 1,
        cols: len,
        row_stride: len,
    }
}
pub(crate) fn load(b: &mut TileIRBuilder, name: &str, index: Expr, len: usize) -> TileVar {
    load_at(b, name, index.clone(), index, len)
}
/// Views can read a physical offset distinct from the logical bounds check.
pub(crate) fn load_at(
    b: &mut TileIRBuilder,
    name: &str,
    offset: Expr,
    index: Expr,
    len: usize,
) -> TileVar {
    let dest = reg(b);
    b.load_global_predicated(dest, name, offset, Expr::Const(0), index, layout(len));
    dest
}
pub(crate) fn store(b: &mut TileIRBuilder, name: &str, value: TileVar, len: usize) {
    store_at(b, name, value, linear(), len);
}
pub(crate) fn store_at(b: &mut TileIRBuilder, name: &str, value: TileVar, index: Expr, len: usize) {
    b.store_global_indexed(
        name,
        value,
        index.clone(),
        (Expr::Const(0), index),
        layout(len),
    );
}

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
    let index = linear();
    let value = load(&mut b, "input", index.clone(), len);
    let result = if accumulate {
        let old = load(&mut b, "output", index.clone(), len);
        let sum = reg(&mut b);
        b.add(sum, old, value);
        sum
    } else {
        value
    };
    b.store_global_predicated("output", result, Expr::Const(0), index, layout(len));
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
