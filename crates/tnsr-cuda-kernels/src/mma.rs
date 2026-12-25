//! Preloaded BF16 matrix products used by attention and packed linear kernels.
//! The caller owns operand staging, alias lifetimes and barriers.
use crate::tile::*;

pub(crate) fn bf16_schedule(m: usize, n: usize, k: usize, warps: usize) -> MatMulSchedule {
    schedule(
        MatMulTile { m, n, k },
        warps as u32,
        (m / 16, n / 16),
        (1, 1),
        (SharedLayout::row_major(k), SharedLayout::row_major(n)),
    )
}

pub fn schedule(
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
pub fn fragment(b: &mut ScalarBuilder, s: MatMulSchedule) -> TileVar {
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
pub fn mma(b: &mut ScalarBuilder, dest: TileVar, a: TileVar, rhs: TileVar, s: MatMulSchedule) {
    b.stmts.push(Stmt::MatMul {
        dest,
        a,
        b: rhs,
        layout: MatMulLayout::NN,
        schedule: s,
    });
}
pub fn convert(b: &mut ScalarBuilder, dest: TileVar, src: TileVar) {
    b.stmts.push(Stmt::ConvertLayout {
        dest,
        src,
        coordinates: None,
    });
}

/// Alias a submatrix of an existing arena. Its lifetime is scheduled by the caller.
pub fn view(
    b: &mut ScalarBuilder,
    arena: TileVar,
    offset: usize,
    dtype: DType,
    rows: usize,
    cols: usize,
    layout: SharedLayout,
) -> TileVar {
    let dest = b.var();
    b.stmts.push(Stmt::ViewSharedArena {
        dest,
        arena,
        byte_offset: offset,
        dtype,
        rows,
        cols,
        layout,
    });
    dest
}

/// Convert an accumulator to shared memory before the block consumes it.
pub fn exchange(b: &mut ScalarBuilder, dest: TileVar, src: TileVar) {
    convert(b, dest, src);
    b.barrier();
}

/// Distribute contiguous elements over a (32, warps, 1) block. The callback
/// owns any tail predicates and extra unrolled accesses within a round.
pub fn distribute(
    b: &mut ScalarBuilder,
    name: String,
    rounds: usize,
    stride: usize,
    f: impl FnOnce(&mut ScalarBuilder, Expr) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let limit = Expr::Const(i64::try_from(rounds)?);
    b.fold(name, limit, vec![], |b, round| {
        let offset = round * stride + Expr::ThreadIdx(Dim::Y) * 32usize + Expr::ThreadIdx(Dim::X);
        f(b, offset)
    })
}
