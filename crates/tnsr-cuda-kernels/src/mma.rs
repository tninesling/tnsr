//! Synchronous BF16 matrix tiles shared by linear and attention kernels.
//! One 16x16 FP32 accumulator per computing warp.
use crate::tile::*;

pub(crate) fn shared(b: &mut ScalarBuilder, rows: usize, cols: usize, dtype: DType) -> TileVar {
    shared_layout(b, rows, cols, dtype, SharedLayout::row_major(cols))
}

pub(crate) fn shared_layout(
    b: &mut ScalarBuilder,
    rows: usize,
    cols: usize,
    dtype: DType,
    physical: SharedLayout,
) -> TileVar {
    let var = b.var();
    b.stmts.push(Stmt::AllocTile {
        var,
        space: MemorySpace::Shared,
        layout: TileLayout::Shared(physical),
        dtype,
        rows,
        cols,
    });
    var
}

pub(crate) fn bf16_schedule(m: usize, n: usize, k: usize, warps: usize) -> MatMulSchedule {
    schedule(
        MatMulTile { m, n, k },
        warps as u32,
        (m / 16, n / 16),
        (1, 1),
        (SharedLayout::row_major(k), SharedLayout::row_major(n)),
    )
}

pub(super) fn schedule(
    tile: MatMulTile,
    warps: u32,
    warp_topology: (usize, usize),
    warp_fragments: (usize, usize),
    operand_layouts: (SharedLayout, SharedLayout),
) -> MatMulSchedule {
    MatMulSchedule {
        plan: MatMulPlan::TensorCoreBF16,
        logical_shape: tile,
        grid_group_m: 1,
        block_tile: tile,
        instruction_tile: MatMulTile {
            m: 16,
            n: 16,
            k: 16,
        },
        block_threads: (32, warps, 1),
        warp_topology,
        warp_fragments,
        accumulator_exchange: MatMulAccumulatorExchange::FullTile,
        fragment_load: MatMulFragmentLoad::PreloadAll,
        operand_layouts,
        pipeline_stages: 1,
        reuse_shared_memory: false,
        copy_bytes: 0,
        async_operands: (false, false),
        operand_dtype: DType::BF16,
        storage_dtype: DType::BF16,
        accumulator_layout: MatMulAccumulatorLayout::WarpFragment,
    }
}
pub(super) fn fragment(b: &mut ScalarBuilder, s: MatMulSchedule) -> TileVar {
    let var = b.var();
    b.stmts.push(Stmt::AllocTile {
        var,
        space: MemorySpace::Fragment,
        layout: s.accumulator_tile_layout(),
        dtype: DType::F32,
        rows: s.block_tile.m,
        cols: s.block_tile.n,
    });
    var
}
pub(super) fn mma(
    b: &mut ScalarBuilder,
    dest: TileVar,
    a: TileVar,
    rhs: TileVar,
    s: MatMulSchedule,
) {
    b.stmts.push(Stmt::MatMul {
        dest,
        a,
        b: rhs,
        layout: MatMulLayout::NN,
        schedule: s,
    });
}
pub(super) fn convert(b: &mut ScalarBuilder, dest: TileVar, src: TileVar) {
    b.stmts.push(Stmt::ConvertLayout {
        dest,
        src,
        coordinates: None,
    });
}

pub(crate) fn to_shared(b: &mut ScalarBuilder, dest: TileVar, src: TileVar) {
    convert(b, dest, src);
    b.barrier();
}
