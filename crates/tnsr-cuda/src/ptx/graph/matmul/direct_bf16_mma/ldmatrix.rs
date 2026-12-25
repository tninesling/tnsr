//! BF16 m16n8k16 products from explicit x4 providers. Physical row-major
//! right operands use x4.trans to place adjacent K values in each register.
use super::*;
fn load<'a>(
    func: &mut Function<'a>,
    ctx: &LoweringContext<'a>,
    tile: TileVar,
    (row, col): (Expr, Expr),
    transpose: bool,
) -> Vec<Operand<'a, B32>> {
    let addr = shared_coordinate_address(func, ctx, tile, &row, &col);
    let frags = (0..4).map(|_| func.add_b32_register()).collect::<Vec<_>>();
    if !transpose {
        func.add_inst(Inst::LdMatrixX4B16 {
            frags: frags.clone(),
            addr,
        });
    } else {
        func.add_inst(Inst::LdMatrixX4TransB16 {
            frags: frags.clone(),
            addr,
        });
    }
    frags
}
pub(super) fn lower<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    dest: TileVar,
    a: TileVar,
    b: TileVar,
    schedule: &crate::tile::MatMulSchedule,
) {
    use crate::ptx::graph::bf16_ldmatrix_provider_expr as provider;
    let layout = ctx.tile_layouts[&dest];
    // Eight accumulators per 16x16 fragment, two fragments along M.
    let columns = layout.explicit_bf16_mma_elements() / 16;
    let accum = ctx.fragment_regs[&dest].clone();
    let a = ctx.reg_to_shared.get(&a).copied().unwrap_or(a);
    let b = ctx.reg_to_shared.get(&b).copied().unwrap_or(b);
    for k in (0..schedule.block_tile.k).step_by(16) {
        let left = (0..2)
            .map(|m| load(func, ctx, a, provider(true, m, k), false))
            .collect::<Vec<_>>();
        for n in 0..columns {
            let (coordinates, transpose) = match layout {
                TileLayout::Bf16MmaAccumulator128x64LdmatrixNn => {
                    (rectangular_provider(n, k), true)
                }
                #[cfg(test)]
                TileLayout::Bf16MmaAccumulator128LdmatrixNn => (
                    crate::ptx::graph::bf16_ldmatrix_nn_provider_expr(n, k),
                    true,
                ),
                _ => (provider(false, n, k), false),
            };
            let right = load(func, ctx, b, coordinates, transpose);
            for half in 0..2 {
                for (m, lhs) in left.iter().enumerate() {
                    let offset = 8 * (m * columns + n) + 4 * half;
                    let c = accum[offset..offset + 4].to_vec();
                    func.add_inst(Inst::MmaBf16M16N8K16 {
                        d_frags: c.clone(),
                        a_frags: lhs.clone(),
                        b_frags: right[2 * half..2 * half + 2].to_vec(),
                        c_frags: c,
                    });
                }
            }
        }
    }
}

pub(in crate::ptx::graph) fn rectangular_provider(fragment: usize, k: usize) -> (Expr, Expr) {
    let lane = Expr::ThreadIdx(Dim::X);
    let warp = Expr::ThreadIdx(Dim::Y);
    let r = Expr::BitAnd(Box::new(lane.clone()), 7);
    let u = Expr::ShiftRight(Box::new(lane), 3);
    (
        constant(k) + Expr::BitAnd(Box::new(u.clone()), 1) * 8usize + r,
        Expr::BitAnd(Box::new(warp), 1) * 32usize
            + constant(fragment * 16)
            + Expr::ShiftRight(Box::new(u), 1) * 8usize,
    )
}
