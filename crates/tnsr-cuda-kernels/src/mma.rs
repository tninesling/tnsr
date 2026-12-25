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
    let tile = MatMulTile { m, n, k };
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
        block_threads: (32, warps as u32, 1),
        warp_topology: (m / 16, n / 16),
        warp_fragments: (1, 1),
        accumulator_exchange: crate::tile::MatMulAccumulatorExchange::FullTile,
        fragment_load: crate::tile::MatMulFragmentLoad::PreloadAll,
        operand_layouts: (SharedLayout::row_major(k), SharedLayout::row_major(n)),
        pipeline_stages: 1,
        reuse_shared_memory: false,
        copy_bytes: 0,
        async_operands: (false, false),
        operand_dtype: DType::BF16,
        storage_dtype: DType::BF16,
        accumulator_layout: MatMulAccumulatorLayout::WarpFragment,
    }
}

pub(crate) fn fragment(b: &mut ScalarBuilder, schedule: MatMulSchedule) -> TileVar {
    let var = b.var();
    b.stmts.push(Stmt::AllocTile {
        var,
        space: MemorySpace::Fragment,
        layout: schedule.accumulator_tile_layout(),
        dtype: DType::F32,
        rows: schedule.block_tile.m,
        cols: schedule.block_tile.n,
    });
    var
}

pub(crate) fn mma(
    b: &mut ScalarBuilder,
    dest: TileVar,
    a: TileVar,
    rhs: TileVar,
    schedule: MatMulSchedule,
) {
    b.stmts.push(Stmt::MatMul {
        dest,
        a,
        b: rhs,
        layout: MatMulLayout::NN,
        schedule,
    });
}

pub(crate) fn to_shared(b: &mut ScalarBuilder, dest: TileVar, src: TileVar) {
    b.stmts.push(Stmt::ConvertLayout {
        dest,
        src,
        coordinates: None,
    });
    b.barrier();
}
