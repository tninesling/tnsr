//! Fixed-order row partials and repair for gradient norm reduction.
use crate::tensor::BinaryOp;
use crate::tile::{
    Block, DType, Dim, Expr, KernelParam, MemorySpace, RegionInput, RegionValue, ScalarBinaryOp,
    ScalarBuilder, ScalarExpr, ScalarMemory, ScalarPredicate, SharedLayout, Stmt, TileIR,
    TileLayout, TileVar, VirtualTensor,
};
use anyhow::{Context, Result, ensure};
use std::ops::Range;
pub const ROW_ELEMENTS: usize = 1024;
pub const ROW_THREADS: usize = 128;

fn arithmetic(op: BinaryOp, a: impl Into<ScalarExpr>, b: impl Into<ScalarExpr>) -> ScalarExpr {
    ScalarExpr::binary(ScalarBinaryOp::Arithmetic(op), a, b)
}
fn shared(b: &mut ScalarBuilder) -> TileVar {
    let shared = b.var();
    b.stmts.push(Stmt::AllocTile {
        var: shared,
        space: MemorySpace::Shared,
        layout: TileLayout::Shared(SharedLayout::row_major(ROW_THREADS)),
        dtype: DType::F32,
        rows: 1,
        cols: ROW_THREADS,
    });
    shared
}
fn finish_row(b: &mut ScalarBuilder, scratch: TileVar, dot: TileVar, row: Expr) -> Result<()> {
    let lane = Expr::ThreadIdx(Dim::X);
    b.store(ScalarMemory::Shared(scratch), lane.clone(), dot);
    b.barrier();
    for stride in [64, 32, 16, 8, 4, 2, 1] {
        b.when(
            ScalarPredicate::IndexLt {
                lhs: lane.clone(),
                rhs: Expr::Const(stride),
            },
            |b| {
                let peer = b.load(
                    ScalarMemory::Shared(scratch),
                    lane.clone() + Expr::Const(stride),
                );
                b.set(dot, arithmetic(BinaryOp::Add, dot, peer));
                b.store(ScalarMemory::Shared(scratch), lane.clone(), dot);
                Ok(())
            },
        )?;
        b.barrier();
    }
    b.when(
        ScalarPredicate::IndexLt {
            lhs: lane,
            rhs: Expr::Const(1),
        },
        |b| {
            let value = b.load(ScalarMemory::Shared(scratch), Expr::Const(0));
            b.store(ScalarMemory::Global("partials".into()), row, value);
            Ok(())
        },
    )?;
    Ok(())
}
/// One CTA intersects one GLOBAL row. Parameter-local output pointers still
/// address only the checked range; the source view is evaluated at local indices.
pub fn accumulate_ir(
    view: &VirtualTensor,
    source_shape: &[usize],
    range: Range<usize>,
) -> Result<TileIR> {
    let len = range
        .end
        .checked_sub(range.start)
        .context("invalid norm accumulation range")?;
    ensure!(
        crate::extent(&view.shape)? == len,
        "norm gradient extent mismatch"
    );
    ensure!(
        matches!(view.dtype, DType::F32 | DType::BF16),
        "norm gradient storage unsupported"
    );
    let mut b = ScalarBuilder::default();
    let scratch = shared(&mut b);
    let row = Expr::BlockIdx(Dim::X) + Expr::Const(i64::try_from(range.start / ROW_ELEMENTS)?);
    let local_start = Expr::Sub(
        Box::new(row.clone() * ROW_ELEMENTS),
        Box::new(Expr::Const(i64::try_from(range.start)?)),
    );
    let descriptor = RegionInput {
        node: view.source,
        value: RegionValue(0),
        tensor: view.clone(),
        source_shape: source_shape.to_vec(),
    };
    let mut actual = Vec::new();
    for part in 0..8 {
        let local = local_start.clone()
            + Expr::ThreadIdx(Dim::X)
            + Expr::Const((part * ROW_THREADS) as i64);
        let value = b.value(ScalarExpr::Constant(0.));
        b.when(
            ScalarPredicate::IndexLt {
                lhs: local.clone(),
                rhs: Expr::Const(i64::try_from(len)?),
            },
            |b| {
                let index =
                    crate::tile::region::input_element_index(&descriptor, &view.shape, &local)?;
                let incoming = b.load(ScalarMemory::Global("gradient".into()), index);
                // Preserve +0 + incoming, including the stored signed-zero result.
                b.set(
                    value,
                    arithmetic(BinaryOp::Add, ScalarExpr::Constant(0.), incoming),
                );
                b.store(ScalarMemory::Global("accumulated".into()), local, value);
                Ok(())
            },
        )?;
        actual.push(value);
    }
    // Both predicates depend on blockIdx/constants only. Every lane follows the
    // same branch through all barriers. The first predicate excludes wrapped
    // negative local_start before the second adds 1023.
    b.when(
        ScalarPredicate::IndexLt {
            lhs: local_start.clone(),
            rhs: Expr::Const(i64::try_from(len)?),
        },
        |b| {
            b.when(
                ScalarPredicate::IndexLt {
                    lhs: local_start + Expr::Const((ROW_ELEMENTS - 1) as i64),
                    rhs: Expr::Const(i64::try_from(len)?),
                },
                |b| {
                    let dot = b.value(ScalarExpr::Constant(0.));
                    for value in actual {
                        b.set(
                            dot,
                            arithmetic(BinaryOp::Add, dot, arithmetic(BinaryOp::Mul, value, value)),
                        );
                    }
                    finish_row(b, scratch, dot, row)
                },
            )
        },
    )?;
    Ok(TileIR {
        kernel_name: "resident_accumulate_norm_rows".into(),
        params: vec![
            KernelParam {
                name: "gradient".into(),
                dtype: view.dtype,
                is_input: true,
            },
            KernelParam {
                name: "accumulated".into(),
                dtype: DType::F32,
                is_input: false,
            },
            KernelParam {
                name: "partials".into(),
                dtype: DType::F32,
                is_input: false,
            },
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: ROW_THREADS * 4,
    })
}
pub fn repair_ir() -> Result<TileIR> {
    let mut b = ScalarBuilder::default();
    let scratch = shared(&mut b);
    b.stmts.push(Stmt::LoadIndex {
        name: "norm_row".into(),
        source: "rows".into(),
        index: Expr::BlockIdx(Dim::X),
    });
    let row = Expr::Var("norm_row".into());
    let dot = b.value(ScalarExpr::Constant(0.));
    for part in 0..8 {
        let index = row.clone() * ROW_ELEMENTS
            + Expr::ThreadIdx(Dim::X)
            + Expr::Const((part * ROW_THREADS) as i64);
        let g = b.load(ScalarMemory::Global("gradient".into()), index);
        b.set(
            dot,
            arithmetic(BinaryOp::Add, dot, arithmetic(BinaryOp::Mul, g, g)),
        );
    }
    finish_row(&mut b, scratch, dot, row)?;
    Ok(TileIR {
        kernel_name: "resident_norm_boundary_rows".into(),
        params: vec![
            KernelParam {
                name: "gradient".into(),
                dtype: DType::F32,
                is_input: true,
            },
            KernelParam {
                name: "rows".into(),
                dtype: DType::U32,
                is_input: true,
            },
            KernelParam {
                name: "partials".into(),
                dtype: DType::F32,
                is_input: false,
            },
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: ROW_THREADS * 4,
    })
}
