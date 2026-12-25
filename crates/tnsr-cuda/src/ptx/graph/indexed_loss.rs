//! Schedule ordered f32 indexed losses by row, including promoted BF16 logits.
use super::*;
mod cooperative_ordered;

pub(super) const ROW_THREADS: u32 = 256;

#[derive(Clone, Copy)]
pub(super) struct RowSchedule {
    pub rows: u32,
    pub vocabulary: usize,
    pub output_len: usize,
    pub threads: u32,
    pub pass: Pass,
    pub cooperative: bool,
}

pub(super) fn schedule_for_ir(ir: &TileIR) -> Option<RowSchedule> {
    if ir
        .body
        .stmts
        .iter()
        .filter(|s| !matches!(s, Stmt::BoundsCheck { .. }))
        .count()
        != 1
    {
        return None;
    }
    let (vocabulary, rows, pass, cooperative) = ir.body.stmts.iter().find_map(|stmt| {
        let (vocabulary, row_count, pass, cooperative) = match stmt {
            Stmt::IndexedCrossEntropy {
                vocabulary,
                row_count,
            } => (vocabulary, row_count, Pass::Forward, false),
            Stmt::IndexedCrossEntropyBackward {
                vocabulary,
                row_count,
            } => (vocabulary, row_count, Pass::Backward, false),
            Stmt::IndexedCrossEntropyCooperativeOrdered {
                vocabulary,
                row_count,
            } => (vocabulary, row_count, Pass::Forward, true),
            Stmt::IndexedCrossEntropyBackwardCooperativeOrdered {
                vocabulary,
                row_count,
            } => (vocabulary, row_count, Pass::Backward, true),
            _ => return None,
        };
        Some((*vocabulary, *row_count, pass, cooperative))
    })?;
    if !(256..=65536).contains(&vocabulary)
        || rows == 0
        || rows.checked_mul(vocabulary)? > u32::MAX as usize
        || ir.params.iter().any(|p| {
            let (name, dtype) = (p.name.as_str(), p.dtype);
            dtype != DType::F32
                && !(name == "targets" && dtype == DType::U32)
                && !(name == "logits" && dtype == DType::BF16)
        })
    {
        return None;
    }
    if cooperative && (vocabulary != cooperative_ordered::VOCABULARY || !pass.parameters(ir)) {
        return None;
    }
    Some(RowSchedule {
        rows: u32::try_from(rows).ok()?,
        vocabulary,
        output_len: if pass == Pass::Forward {
            rows
        } else {
            rows * vocabulary
        },
        threads: if pass == Pass::Forward && !cooperative {
            32
        } else {
            ROW_THREADS
        },
        pass,
        cooperative,
    })
}

fn skip_followers<'a>(func: &mut Function<'a>, lane: Operand<'a, U64>, target: &'a str) {
    let follower = func.add_predicate_register();
    func.add_inst(Inst::setp_ne_u64(
        follower.clone(),
        lane,
        Operand::imm_u64(0),
    ));
    func.add_inst(Inst::Bra {
        condition: follower,
        target,
    });
}

fn emit_row_softmax_stats<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    row_start: Operand<'a, U64>,
    vocabulary: usize,
) -> (Operand<'a, F32>, Operand<'a, F32>) {
    // Ordered serial statistics, including the increasing-column left fold.
    let mut fold = |prefix: &str, identity: f32, maximum: Option<Operand<'a, F32>>| {
        let acc = func.add_f32_register();
        func.add_inst(Inst::mov_f32(acc.clone(), Operand::imm_f32(identity)));
        let start = bumpalo::format!(in ctx.arena, "{prefix}_{}",ctx.label_counter).into_bump_str();
        let end =
            bumpalo::format!(in ctx.arena, "{prefix}_end_{}",ctx.label_counter).into_bump_str();
        ctx.label_counter += 1;
        let columns = counted_loop(func, start, end, vocabulary, Operand::imm_u64(0), 1);
        let x = load_logit(func, ctx, row_start.clone(), columns.counter.clone());
        if let Some(maximum) = maximum {
            let exp = shifted_exp(func, x, maximum);
            func.add_inst(Inst::add_f32(acc.clone(), acc.clone(), exp));
        } else {
            func.add_inst(Inst::max_f32(acc.clone(), acc.clone(), x));
        }
        end_counted_loop(func, columns);
        acc
    };
    let max = fold("ce_max", f32::NEG_INFINITY, None);
    let sum = fold("ce_sum", 0., Some(max.clone()));
    (max, sum)
}

fn load_logit<'a>(
    func: &mut Function<'a>,
    ctx: &LoweringContext<'a>,
    start: Operand<'a, U64>,
    column: Operand<'a, U64>,
) -> Operand<'a, F32> {
    let offset = func.add_u64_register();
    func.add_inst(Inst::add_u64(offset.clone(), start, column));
    load_param_f32_at(func, ctx, "logits", offset)
}

fn shifted_exp<'a>(
    func: &mut Function<'a>,
    x: Operand<'a, F32>,
    max: Operand<'a, F32>,
) -> Operand<'a, F32> {
    let shifted = func.add_f32_register();
    func.add_inst(Inst::sub_f32(shifted.clone(), x, max));
    emit_exp(func, shifted)
}

pub(super) fn lower_forward<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    vocabulary: usize,
    cooperative: bool,
) {
    let row = if cooperative {
        lower_expr(func, ctx, &Expr::BlockIdx(Dim::X))
    } else if ctx.indexed_loss_rows.is_some() {
        let lane = lower_expr(func, ctx, &Expr::ThreadIdx(Dim::X));
        skip_followers(func, lane, ctx.return_label);
        lower_expr(func, ctx, &Expr::BlockIdx(Dim::X))
    } else {
        global_linear_tid(func)
    };
    let start = multiply_u64(func, row.clone(), vocabulary);
    let (maximum, sum) = if cooperative {
        let stats = cooperative_ordered::row_stats_ordered_sum(func, ctx, start.clone());
        // All collective barriers must precede this exit.
        let lane = lower_expr(func, ctx, &Expr::ThreadIdx(Dim::X));
        skip_followers(func, lane, ctx.return_label);
        (stats.maximum, stats.sum)
    } else {
        emit_row_softmax_stats(func, ctx, start.clone(), vocabulary)
    };
    let target = load_index_at(func, ctx, "targets", row.clone());
    let logit = load_logit(func, ctx, start, target);
    let shifted = func.add_f32_register();
    func.add_inst(Inst::sub_f32(shifted.clone(), maximum, logit));
    let log_sum = emit_log(func, sum);
    let loss = func.add_f32_register();
    func.add_inst(Inst::add_f32(loss.clone(), shifted, log_sum));
    store_param_f32_at(func, ctx, "output", row, loss);
}

pub(super) fn lower_element<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    vocabulary: usize,
) {
    let tid = global_linear_tid(func);
    let row = quotient_u64(func, tid.clone(), vocabulary);
    let start = multiply_u64(func, row.clone(), vocabulary);
    let col = func.add_u64_register();
    func.add_inst(Inst::sub_u64(col.clone(), tid.clone(), start.clone()));
    let (max, sum) = emit_row_softmax_stats(func, ctx, start, vocabulary);
    let p = probability(func, ctx, tid.clone(), max, sum);
    let target = load_index_at(func, ctx, "targets", row.clone());
    let difference = subtract_indicator(func, p, col, target);
    let upstream = load_param_f32_at(func, ctx, "grad_output", row);
    store_gradient(func, ctx, tid, difference, upstream);
}

pub(super) fn lower_backward<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    vocabulary: usize,
    cooperative: bool,
) {
    let row = lower_expr(func, ctx, &Expr::BlockIdx(Dim::X));
    let lane = lower_expr(func, ctx, &Expr::ThreadIdx(Dim::X));
    let row_start = multiply_u64(func, row.clone(), vocabulary);
    let (maximum, sum) = if cooperative {
        let stats = cooperative_ordered::row_stats_ordered_sum(func, ctx, row_start.clone());
        (stats.maximum, stats.sum)
    } else {
        let shared_name = ctx.arena.alloc_str("ce_row_stats");
        func.add_shared_memory(shared_name, 2 * std::mem::size_of::<f32>());
        let base = func.add_u64_register();
        func.add_inst(Inst::mov_u64(base.clone(), Operand::symbol(shared_name)));
        let sum_address = func.add_u64_register();
        func.add_inst(Inst::add_u64(
            sum_address.clone(),
            base.clone(),
            Operand::imm_u64(4),
        ));
        let broadcast = next_label(ctx, "ce_row_broadcast");
        skip_followers(func, lane.clone(), broadcast);
        // Exactly the original increasing-column loops, initial values, exp
        // approximation and f32 sum. Only redundant executions are removed.
        let (maximum, sum) = emit_row_softmax_stats(func, ctx, row_start.clone(), vocabulary);
        func.add_inst(Inst::store_shared_scalar_f32(base.clone(), maximum));
        func.add_inst(Inst::store_shared_scalar_f32(sum_address.clone(), sum));
        func.add_inst(Inst::Label(broadcast));
        func.add_inst(Inst::BarSync { barrier_id: 0 });
        let maximum = func.add_f32_register();
        let sum = func.add_f32_register();
        func.add_inst(Inst::load_shared_scalar_f32(maximum.clone(), base));
        func.add_inst(Inst::load_shared_scalar_f32(sum.clone(), sum_address));
        (maximum, sum)
    };
    let target = load_index_at(func, ctx, "targets", row.clone());
    let upstream = load_param_f32_at(func, ctx, "grad_output", row);
    let columns = begin_strided_counted_loop(
        func,
        ctx,
        "ce_row_column",
        vocabulary,
        lane,
        u64::from(ROW_THREADS),
    );
    let offset = func.add_u64_register();
    func.add_inst(Inst::add_u64(
        offset.clone(),
        row_start,
        columns.counter.clone(),
    ));
    let p = probability(func, ctx, offset.clone(), maximum, sum);
    let difference = subtract_indicator(func, p, columns.counter.clone(), target);
    store_gradient(func, ctx, offset, difference, upstream);
    end_counted_loop(func, columns);
}

fn probability<'a>(
    func: &mut Function<'a>,
    ctx: &LoweringContext<'a>,
    offset: Operand<'a, U64>,
    maximum: Operand<'a, F32>,
    sum: Operand<'a, F32>,
) -> Operand<'a, F32> {
    let logit = load_param_f32_at(func, ctx, "logits", offset);
    let exponential = shifted_exp(func, logit, maximum);
    let p = func.add_f32_register();
    func.add_inst(Inst::div_f32(p.clone(), exponential, sum));
    p
}
fn subtract_indicator<'a>(
    func: &mut Function<'a>,
    probability: Operand<'a, F32>,
    column: Operand<'a, U64>,
    target: Operand<'a, U64>,
) -> Operand<'a, F32> {
    let is_target = func.add_predicate_register();
    func.add_inst(Inst::setp_eq_u64(is_target.clone(), column, target));
    let indicator = func.add_f32_register();
    func.add_inst(Inst::selp_f32(
        indicator.clone(),
        Operand::imm_f32(1.0),
        Operand::imm_f32(0.0),
        is_target,
    ));
    let difference = func.add_f32_register();
    func.add_inst(Inst::sub_f32(difference.clone(), probability, indicator));
    difference
}
fn store_gradient<'a>(
    func: &mut Function<'a>,
    ctx: &LoweringContext<'a>,
    offset: Operand<'a, U64>,
    difference: Operand<'a, F32>,
    upstream: Operand<'a, F32>,
) {
    let gradient = func.add_f32_register();
    func.add_inst(Inst::mul_f32(gradient.clone(), difference, upstream));
    store_param_f32_at(func, ctx, "output", offset, gradient);
}

#[cfg(test)]
#[path = "indexed_loss_tests.rs"]
mod tests;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Pass {
    Forward,
    Backward,
}

impl Pass {
    fn parameters(self, ir: &TileIR) -> bool {
        let expected: &[&str] = match self {
            Self::Forward => &["logits", "targets", "output"],
            Self::Backward => &["logits", "targets", "grad_output", "output"],
        };
        (self == Self::Forward || ir.shared_mem_bytes == 0)
            && ir.params.len() == expected.len()
            && expected.iter().all(|&name| {
                ir.params.iter().any(|p| {
                    p.name == name
                        && p.is_input == (name != "output")
                        && match name {
                            "logits" => matches!(p.dtype, DType::F32 | DType::BF16),
                            "targets" => matches!(p.dtype, DType::F32 | DType::U32),
                            _ => p.dtype == DType::F32,
                        }
                })
            })
    }
    /// Called only for a checked, standalone original statement.
    pub(super) fn apply(self, ir: &mut TileIR) {
        for stmt in &mut ir.body.stmts {
            match (self, &*stmt) {
                (
                    Self::Forward,
                    Stmt::IndexedCrossEntropy {
                        vocabulary,
                        row_count,
                    },
                ) => {
                    *stmt = Stmt::IndexedCrossEntropyCooperativeOrdered {
                        vocabulary: *vocabulary,
                        row_count: *row_count,
                    };
                    ir.kernel_name.push_str("_cooperative_ordered_forward");
                }
                (
                    Self::Backward,
                    Stmt::IndexedCrossEntropyBackward {
                        vocabulary,
                        row_count,
                    },
                ) => {
                    *stmt = Stmt::IndexedCrossEntropyBackwardCooperativeOrdered {
                        vocabulary: *vocabulary,
                        row_count: *row_count,
                    };
                    ir.kernel_name.push_str("_cooperative_ordered_backward");
                }
                _ => continue,
            }
            return;
        }
    }
}

pub(super) fn candidate(ir: &TileIR, limit: usize, forward: bool, backward: bool) -> Option<Pass> {
    let row = schedule_for_ir(ir)?;
    let enabled = match row.pass {
        Pass::Forward => forward,
        Pass::Backward => backward,
    };
    (enabled
        && !row.cooperative
        && row.vocabulary == cooperative_ordered::VOCABULARY
        && limit >= cooperative_ordered::SHARED_BYTES
        && ir.shared_mem_bytes == 0
        && row.pass.parameters(ir))
    .then_some(row.pass)
}

#[cfg(test)]
fn forward_eligible(ir: &TileIR, limit: usize) -> bool {
    candidate(ir, limit, true, false).is_some()
}
#[cfg(test)]
fn enable_cooperative_ordered_backward(ir: &mut TileIR, limit: usize) -> bool {
    let Some(pass) = candidate(ir, limit, false, true) else {
        return false;
    };
    pass.apply(ir);
    true
}
#[cfg(test)]
fn enable_cooperative_ordered_forward(ir: &mut TileIR, limit: usize) -> bool {
    let Some(pass) = candidate(ir, limit, true, false) else {
        return false;
    };
    pass.apply(ir);
    true
}

pub(super) fn cooperative_ordered_resources_fit(
    shared: usize,
    local: usize,
    max_threads: i32,
    active_blocks: u32,
    shared_limit: usize,
) -> bool {
    shared >= cooperative_ordered::SHARED_BYTES
        && shared <= shared_limit
        && local == 0
        && max_threads >= 256
        && active_blocks >= 1
}

#[cfg(test)]
mod cooperative_tests;

#[cfg(test)]
mod forward_tests;
