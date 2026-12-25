//! Cooperative max/exp with the original +0 increasing-column F32 sum.
//! Forward and backward share this helper. All 256 lanes must reach all barriers.
//! Numerical parallel-sum-tree proposals remain undeclared and disconnected.
use super::*;

const CONTRIBUTORS: usize = ROW_THREADS as usize;
pub(super) const VOCABULARY: usize = 4096;

pub(super) struct RowStatistics<'a> {
    pub(super) maximum: Operand<'a, F32>,
    pub(super) sum: Operand<'a, F32>,
    #[cfg(test)]
    pub(super) exponentials: Operand<'a, U64>,
}

pub(super) const SHARED_BYTES: usize = (CONTRIBUTORS + VOCABULARY + 1) * size_of::<f32>();

pub(super) fn row_stats_ordered_sum<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    row_start: Operand<'a, U64>,
) -> RowStatistics<'a> {
    let lane = lower_expr(func, ctx, &Expr::ThreadIdx(Dim::X));
    let name = next_label(ctx, "ce_cooperative_ordered_workspace");
    func.add_shared_memory(name, SHARED_BYTES);
    let max_base = func.add_u64_register();
    func.add_inst(Inst::mov_u64(max_base.clone(), Operand::symbol(name)));
    let exp_base = func.add_u64_register();
    func.add_inst(Inst::add_u64(
        exp_base.clone(),
        max_base.clone(),
        Operand::imm_u64(u64::from(ROW_THREADS) * 4),
    ));
    let sum_address = func.add_u64_register();
    func.add_inst(Inst::add_u64(
        sum_address.clone(),
        exp_base.clone(),
        Operand::imm_u64((VOCABULARY * size_of::<f32>()) as u64),
    ));
    let maximum = func.add_f32_register();
    func.add_inst(Inst::mov_f32(
        maximum.clone(),
        Operand::imm_f32(f32::NEG_INFINITY),
    ));
    let columns = begin_strided_counted_loop(
        func,
        ctx,
        "ce_cooperative_max_column",
        VOCABULARY,
        lane.clone(),
        u64::from(ROW_THREADS),
    );
    let logit = load_logit(func, ctx, row_start.clone(), columns.counter.clone());
    func.add_inst(Inst::max_f32(maximum.clone(), maximum.clone(), logit));
    end_counted_loop(func, columns);
    SharedTree {
        lanes: u64::from(ROW_THREADS),
        spacing: 1,
        op: crate::tensor::ReduceOp::Max,
        join: "ce_cooperative_max_join",
        reuse_address: true,
    }
    .emit(
        func,
        ctx,
        &maximum,
        lane.clone(),
        lane.clone(),
        max_base.clone(),
    );
    let maximum = read_shared(func, max_base);

    let columns = begin_strided_counted_loop(
        func,
        ctx,
        "ce_cooperative_exp_column",
        VOCABULARY,
        lane.clone(),
        u64::from(ROW_THREADS),
    );
    let logit = load_logit(func, ctx, row_start.clone(), columns.counter.clone());
    let exponential = shifted_exp(func, logit, maximum.clone());
    let address = shared_address_for_lane(func, exp_base.clone(), columns.counter.clone());
    func.add_inst(Inst::store_shared_scalar_f32(address, exponential));
    end_counted_loop(func, columns);
    func.add_inst(Inst::BarSync { barrier_id: 0 });

    let broadcast = next_label(ctx, "ce_cooperative_sum_broadcast");
    skip_followers(func, lane, broadcast);
    let sum = func.add_f32_register();
    func.add_inst(Inst::mov_f32(sum.clone(), Operand::imm_f32(0.0)));
    let columns = begin_strided_counted_loop(
        func,
        ctx,
        "ce_cooperative_ordered_column",
        VOCABULARY,
        Operand::imm_u64(0),
        16,
    );
    // Prefetch one contiguous group, then retain its exact increasing-column
    // left fold. Never introduce independent sums or a horizontal tree here.
    let mut prefetched = Vec::with_capacity(16);
    for offset in 0..16_u64 {
        let index = func.add_u64_register();
        func.add_inst(Inst::add_u64(
            index.clone(),
            columns.counter.clone(),
            Operand::imm_u64(offset),
        ));
        let address = shared_address_for_lane(func, exp_base.clone(), index);
        let term = read_shared(func, address);
        prefetched.push(term);
    }
    for term in prefetched {
        func.add_inst(Inst::add_f32(sum.clone(), sum.clone(), term));
    }
    end_counted_loop(func, columns);
    func.add_inst(Inst::store_shared_scalar_f32(sum_address.clone(), sum));
    func.add_inst(Inst::Label(broadcast));
    func.add_inst(Inst::BarSync { barrier_id: 0 });
    let sum = read_shared(func, sum_address);
    RowStatistics {
        maximum,
        sum,
        #[cfg(test)]
        exponentials: exp_base,
    }
}
