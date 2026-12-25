//! Fused reduction regions. The schedule chooses lane ownership and how
//! partials meet. All schedules share producers, indexing and both epilogues.
use super::*;
use crate::tensor::ReduceOp;
use crate::tile::{ReductionInputDomain, ReductionRegion, ReductionSchedule, RegionValue};

struct Fiber<'a> {
    output: Operand<'a, U64>,
    lane: Operand<'a, U64>,
    threads: u64,
}

impl<'a> Fiber<'a> {
    fn serial(func: &mut Function<'a>) -> Self {
        Self {
            output: global_linear_tid(func),
            lane: Operand::imm_u64(0),
            threads: 1,
        }
    }

    fn new(func: &mut Function<'a>, ctx: &LoweringContext<'a>, region: &ReductionRegion) -> Self {
        let thread_count = match region.schedule {
            ReductionSchedule::Serial => return Self::serial(func),
            ReductionSchedule::Subgroup { width } => u64::from(width),
            ReductionSchedule::Block { threads } => u64::from(threads),
        };
        let global_tid = global_linear_tid(func);
        let fiber = func.add_u64_register();
        func.add_inst(Inst::div_u64(
            fiber.clone(),
            global_tid.clone(),
            Operand::imm_u64(thread_count),
        ));
        let outside = func.add_predicate_register();
        func.add_inst(Inst::setp_ge_u64(
            outside.clone(),
            fiber.clone(),
            Operand::imm_u64(region.output_shape.iter().product::<usize>() as u64),
        ));
        func.add_inst(Inst::Bra {
            condition: outside,
            target: ctx.return_label,
        });

        let warp_base = func.add_u64_register();
        func.add_inst(Inst::mul_u64(
            warp_base.clone(),
            fiber.clone(),
            Operand::imm_u64(thread_count),
        ));
        let lane = func.add_u64_register();
        func.add_inst(Inst::sub_u64(lane.clone(), global_tid, warp_base));

        Self {
            output: fiber,
            lane,
            threads: thread_count,
        }
    }

    fn base(
        &self,
        func: &mut Function<'a>,
        input_shape: &[usize],
        output_shape: &[usize],
        axis: usize,
    ) -> (Operand<'a, U64>, usize) {
        let input_strides = contiguous_strides(input_shape);
        let output_strides = contiguous_strides(output_shape);
        let base_offset = func.add_u64_register();
        func.add_inst(Inst::mov_u64(base_offset.clone(), Operand::imm_u64(0)));
        for dimension in 0..output_shape.len() {
            if dimension == axis {
                continue;
            }
            let coordinate = decode_coordinate(
                func,
                self.output.clone(),
                output_strides[dimension],
                output_shape[dimension],
            );
            let contribution = multiply_u64(func, coordinate, input_strides[dimension]);
            func.add_inst(Inst::add_u64(
                base_offset.clone(),
                base_offset.clone(),
                contribution,
            ));
        }

        (base_offset, input_strides[axis])
    }
}

pub(super) fn fold<'a>(
    func: &mut Function<'a>,
    op: ReduceOp,
    acc: &Operand<'a, F32>,
    value: Operand<'a, F32>,
) {
    let combine = match op {
        ReduceOp::Max => Inst::max_f32,
        ReduceOp::Sum | ReduceOp::Mean => Inst::add_f32,
    };
    func.add_inst(combine(acc.clone(), acc.clone(), value));
}

fn element_offset<'a>(
    func: &mut Function<'a>,
    base: &Operand<'a, U64>,
    stride: usize,
    counter: Operand<'a, U64>,
) -> Operand<'a, U64> {
    let contribution = multiply_u64(func, counter, stride);
    let input_offset = func.add_u64_register();
    func.add_inst(Inst::add_u64(
        input_offset.clone(),
        base.clone(),
        contribution,
    ));
    input_offset
}

/// Bare strict reductions share fiber addressing, the counted loop and the
/// FP32 fold with regions, but take the public single-input kernel ABI.
pub(super) fn lower_axis<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    dest: Operand<'a, F32>,
    op: ReduceOp,
    axis: usize,
    input_shape: &[usize],
    output_shape: &[usize],
) {
    let fiber = Fiber::serial(func);
    let (base, stride) = fiber.base(func, input_shape, output_shape, axis);
    let limit = input_shape[axis];
    let acc = func.add_f32_register();
    func.add_inst(Inst::mov_f32(
        acc.clone(),
        Operand::imm_f32(op.identity_f32()),
    ));
    let state = begin_counted_loop(func, ctx, "reduce_axis", limit);
    let offset = element_offset(func, &base, stride, state.counter.clone());
    let value = load_param_f32_at(func, ctx, "input", offset);
    fold(func, op, &acc, value);
    end_counted_loop(func, state);
    // The standalone operation historically divides even for an empty mean.
    if op == ReduceOp::Mean {
        func.add_inst(Inst::div_f32(dest, acc, Operand::imm_f32(limit as f32)));
    } else {
        func.add_inst(Inst::mov_f32(dest, acc));
    }
}

/// Recompute full-domain producers in the second pass only when the
/// epilogue needs the original per-element values alongside the reduction.
pub(super) fn produce<'a>(
    func: &mut Function<'a>,
    ctx: &LoweringContext<'a>,
    region: &ReductionRegion,
    base: &Operand<'a, U64>,
    stride: usize,
    counter: Operand<'a, U64>,
    values: &mut HashMap<RegionValue, Operand<'a, F32>>,
) -> Operand<'a, U64> {
    let input_offset = element_offset(func, base, stride, counter);
    for (index, input) in region.inputs.iter().enumerate() {
        if input.domain == ReductionInputDomain::Full {
            let offset = reduction_region_input_offset(
                func,
                input,
                &region.input_shape,
                input_offset.clone(),
            );
            let value = load_param_f32_at(func, ctx, &format!("input_{index}"), offset);
            values.insert(input.value, value);
        }
    }
    for operation in &region.producer_operations {
        emit_region_op(func, operation, values);
    }

    input_offset
}

pub(super) fn broadcast_leader<'a>(
    func: &mut Function<'a>,
    src: Operand<'a, F32>,
    dest: Operand<'a, F32>,
) {
    let bits = func.add_b32_register();
    func.add_inst(Inst::mov_b32(bits.clone(), src));
    let result = func.add_b32_register();
    func.add_inst(Inst::ShflSyncIdxB32 {
        dst: result.clone(),
        src: bits,
        lane: 0,
    });
    func.add_inst(Inst::mov_f32_b32(dest, result));
}

/// Floating-point addition makes the sequence of shuffle distances observable.
/// Scalar folds descend from 16. Scheduled subgroup reductions ascend from 1.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WarpTree {
    Leader,
    Butterfly,
    Subgroup,
}

impl WarpTree {
    pub(super) fn emit<'a>(self, func: &mut Function<'a>, op: ReduceOp, acc: &Operand<'a, F32>) {
        let distances = match self {
            Self::Subgroup => [1, 2, 4, 8, 16],
            Self::Leader | Self::Butterfly => [16, 8, 4, 2, 1],
        };
        for distance in distances {
            let bits = func.add_b32_register();
            func.add_inst(Inst::mov_b32(bits.clone(), acc.clone()));
            let shuffled = func.add_b32_register();
            let raw = func.add_f32_register();
            let peer = if self == Self::Butterfly {
                func.add_inst(Inst::ShflSyncBflyB32 {
                    dst: shuffled.clone(),
                    src: bits,
                    mask: distance,
                });
                func.add_inst(Inst::mov_f32_b32(raw.clone(), shuffled));
                raw
            } else {
                let valid = func.add_predicate_register();
                func.add_inst(Inst::shfl_sync_down_b32(
                    shuffled.clone(),
                    valid.clone(),
                    bits,
                    distance,
                ));
                func.add_inst(Inst::mov_f32_b32(raw.clone(), shuffled));
                // Keep the subgroup's shuffled value separate from its masked peer.
                let peer = if self == Self::Subgroup {
                    func.add_f32_register()
                } else {
                    raw.clone()
                };
                func.add_inst(Inst::selp_f32(
                    peer.clone(),
                    raw,
                    Operand::imm_f32(op.identity_f32()),
                    valid,
                ));
                peer
            };
            fold(func, op, acc, peer);
        }
    }
}

fn finish_partials<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    region: &ReductionRegion,
    fiber: &Fiber<'a>,
    accumulator: Operand<'a, F32>,
) -> Operand<'a, F32> {
    if region.schedule == ReductionSchedule::Serial {
        return accumulator;
    }
    let thread_count = fiber.threads;
    let reduced_accumulator = func.add_f32_register();
    if matches!(region.schedule, ReductionSchedule::Block { .. }) {
        let reduced = block_reduce_f32(
            func,
            ctx,
            accumulator.clone(),
            fiber.lane.clone(),
            thread_count,
            region.op,
        );
        func.add_inst(Inst::mov_f32(reduced_accumulator.clone(), reduced));
    } else {
        assert_eq!(
            thread_count, 32,
            "PTX subgroup reductions require one CUDA warp"
        );
        WarpTree::Subgroup.emit(func, region.op, &accumulator);
        broadcast_leader(func, accumulator, reduced_accumulator.clone());
    }

    reduced_accumulator
}

pub(super) fn epilogue<'a>(
    func: &mut Function<'a>,
    ctx: &LoweringContext<'a>,
    region: &ReductionRegion,
    output: Operand<'a, U64>,
    reduced: Operand<'a, F32>,
    values: &mut HashMap<RegionValue, Operand<'a, F32>>,
) {
    if region.input_shape != region.output_shape {
        values.clear();
    }
    values.insert(region.reduced_value, reduced);
    for (index, input) in region.inputs.iter().enumerate() {
        if input.domain == ReductionInputDomain::Reduced {
            let offset =
                reduction_region_input_offset(func, input, &region.output_shape, output.clone());
            let value = load_param_f32_at(func, ctx, &format!("input_{index}"), offset);
            values.insert(input.value, value);
        }
    }
    for operation in &region.epilogue_operations {
        emit_region_op(func, operation, values);
    }
}

pub(super) fn store_reduced<'a>(
    func: &mut Function<'a>,
    ctx: &LoweringContext<'a>,
    region: &ReductionRegion,
    offset: Operand<'a, U64>,
    values: &HashMap<RegionValue, Operand<'a, F32>>,
) {
    for (index, output) in region.outputs.iter().enumerate() {
        if region.output_domain(output) == ReductionInputDomain::Reduced {
            let value = values
                .get(&output.value)
                .expect("reduction region output SSA value is unavailable")
                .clone();
            store_param_f32_at(func, ctx, &format!("output_{index}"), offset.clone(), value);
        }
    }
}

pub(super) fn lower_fibers<'a>(
    func: &mut Function<'a>,
    ctx: &mut LoweringContext<'a>,
    region: &ReductionRegion,
) {
    let fiber = Fiber::new(func, ctx, region);
    let serial = region.schedule == ReductionSchedule::Serial;
    let (base, stride) = fiber.base(func, &region.input_shape, &region.output_shape, region.axis);
    let limit = region.input_shape[region.axis];
    let accumulator = func.add_f32_register();
    func.add_inst(Inst::mov_f32(
        accumulator.clone(),
        Operand::imm_f32(region.op.identity_f32()),
    ));
    let reduction = begin_strided_counted_loop(
        func,
        ctx,
        if serial {
            "reduction_region"
        } else {
            "warp_reduction"
        },
        limit,
        fiber.lane.clone(),
        fiber.threads,
    );
    let mut values = HashMap::new();
    let input_offset = produce(
        func,
        ctx,
        region,
        &base,
        stride,
        reduction.counter.clone(),
        &mut values,
    );
    for (index, output) in region.outputs.iter().enumerate() {
        if region.output_domain(output) == ReductionInputDomain::Full
            && values.contains_key(&output.value)
        {
            store_param_f32_at(
                func,
                ctx,
                &format!("output_{index}"),
                input_offset.clone(),
                values[&output.value].clone(),
            );
        }
    }
    let reduction_value = values
        .get(&region.reduction_input)
        .expect("reduction region input SSA value is unavailable")
        .clone();

    fold(func, region.op, &accumulator, reduction_value);
    end_counted_loop(func, reduction);
    let reduced_accumulator = finish_partials(func, ctx, region, &fiber, accumulator);
    // Empty means keep the initial zero.
    let reduced = if region.op == ReduceOp::Mean && limit != 0 {
        let value = func.add_f32_register();
        func.add_inst(Inst::div_f32(
            value.clone(),
            reduced_accumulator,
            Operand::imm_f32(limit as f32),
        ));
        value
    } else {
        reduced_accumulator
    };
    epilogue(
        func,
        ctx,
        region,
        fiber.output.clone(),
        reduced,
        &mut values,
    );
    let skip_store = (!serial).then(|| {
        let skip_store = next_label(ctx, "warp_reduction_skip_store");
        let not_leader = func.add_predicate_register();
        func.add_inst(Inst::setp_ne_u64(
            not_leader.clone(),
            fiber.lane.clone(),
            Operand::imm_u64(0),
        ));
        func.add_inst(Inst::Bra {
            condition: not_leader,
            target: skip_store,
        });
        skip_store
    });
    store_reduced(func, ctx, region, fiber.output, &values);
    if let Some(label) = skip_store {
        func.add_inst(Inst::Label(label));
    }
    if !region.full_epilogue_operations.is_empty() {
        let full = begin_strided_counted_loop(
            func,
            ctx,
            if serial {
                "reduction_full_epilogue"
            } else {
                "cooperative_full_epilogue"
            },
            limit,
            fiber.lane,
            fiber.threads,
        );
        let full_offset = produce(
            func,
            ctx,
            region,
            &base,
            stride,
            full.counter.clone(),
            &mut values,
        );
        for operation in &region.full_epilogue_operations {
            emit_region_op(func, operation, &mut values);
        }
        for (index, output) in region.outputs.iter().enumerate() {
            if region.output_domain(output) == ReductionInputDomain::Full {
                let value = values
                    .get(&output.value)
                    .expect("full reduction epilogue output SSA value is unavailable")
                    .clone();
                store_param_f32_at(
                    func,
                    ctx,
                    &format!("output_{index}"),
                    full_offset.clone(),
                    value,
                );
            }
        }
        end_counted_loop(func, full);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        graph::TensorGraph,
        ptx::{PtxExecutionPlan, PtxReductionMode},
        tensor::TensorExpr,
    };
    #[test]
    fn standalone_axis_loop_has_constant_size_and_ordered_f32_fold() -> anyhow::Result<()> {
        for axis in 0..2 {
            for width in [1, 8192] {
                let mut shape = vec![16, 16];
                shape[axis] = width;
                let x = TensorExpr::<f32>::input("x", shape);
                for (expr, instruction, mean) in [
                    (x.clone().reduce_sum(axis), "add.f32", false),
                    (x.clone().reduce_max(axis), "max.f32", false),
                    (x.clone().reduce_mean(axis), "add.f32", true),
                ] {
                    let graph: TensorGraph<f32> = expr.into();
                    let plan = tnsr_compiler::ExecutionPlan::build(&graph)?;
                    let src = PtxGraph::from(plan.lower(&graph)?).to_ptx();
                    assert!(src.contains("reduce_axis_loop"), "{src}");
                    assert_eq!(src.matches("ld.global.f32").count(), 1);
                    assert_eq!(src.matches(instruction).count(), 1, "{src}");
                    assert_eq!(
                        src.lines()
                            .any(|l| l.contains("div.") && l.contains(".f32")),
                        mean
                    );
                    assert!(!src.contains("shfl."));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn full_epilogue_replays_producer_after_the_selected_tree() -> anyhow::Result<()> {
        for (width, barriers, broadcasts) in [(7, 0, 0), (127, 0, 1), (1024, 8, 0)] {
            let x = TensorExpr::<f32>::input("x", vec![2, width]).exp();
            let sum = x.clone().reduce_sum(1).broadcast(vec![2, width]);
            let graph: TensorGraph<f32> = (x / sum).into();
            let plan = PtxExecutionPlan::build_with_reduction_mode(
                &graph,
                PtxReductionMode::DeterministicTree,
            )?;
            let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
            tiles.add_reduction_regions(plan.reduction_regions())?;
            let src = PtxGraph::from(tiles).module_source();
            let (before, after) = src.split_once("full_epilogue_loop").unwrap();
            assert_eq!(before.matches("ex2.approx").count(), 1);
            assert_eq!(before.matches("bar.sync").count(), barriers);
            assert_eq!(before.matches("shfl.sync.idx").count(), broadcasts);
            assert_eq!(after.matches("ex2.approx").count(), 1);
            assert_eq!(after.matches("st.global.f32").count(), 1);
        }
        Ok(())
    }
}
