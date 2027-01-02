const TEST_SUBGROUP_WIDTH: u32 = 32;
const TEST_BLOCK_THREADS: u32 = 128;
const TEST_BLOCK_THRESHOLD: usize = 256;

struct TestTarget;
impl crate::PlanningTarget for TestTarget {
    fn max_matmul_batch(&self) -> usize {
        65535
    }
    fn reduction_schedule(&self, extent: usize) -> ReductionSchedule {
        if extent >= TEST_BLOCK_THRESHOLD {
            ReductionSchedule::Block {
                threads: TEST_BLOCK_THREADS,
            }
        } else if extent >= TEST_SUBGROUP_WIDTH as usize {
            ReductionSchedule::Subgroup {
                width: TEST_SUBGROUP_WIDTH,
            }
        } else {
            ReductionSchedule::Serial
        }
    }
}
impl ExecutionPlan {
    fn build_with_reduction_mode<D: crate::tile::TileDType, G>(
        graph: &TensorGraph<D, G>,
        mode: ReductionMode,
    ) -> Result<Self> {
        Self::build_for(graph, mode, &TestTarget)
    }
}
use super::*;
use crate::tensor::TensorExpr;

#[test]
fn contraction_cycle_is_a_typed_error_even_with_context() {
    let graph: TensorGraph<f32> = TensorExpr::input("x", vec![4]).relu().exp().log().into();
    let order = graph.toposort();
    // Combining nonadjacent operations would put the intervening Exp both
    // before and after the region in the contracted graph.
    let region =
        FusionRegion::from_graph(&graph, vec![order[1], order[3]], vec![order[3]]).unwrap();
    let error = ExecutionPlan::build_with_regions(
        &graph,
        &order,
        vec![region],
        Vec::new(),
        Vec::new(),
        order.last().copied(),
    )
    .unwrap_err()
    .context("while evaluating a fusion candidate");
    assert_eq!(
        error.downcast_ref::<FusionPlanError>(),
        Some(&FusionPlanError::ContractionCycle)
    );
}

#[test]
fn pointwise_diamond_forms_one_closed_region_without_graph_mutation() {
    let input = TensorExpr::constant(vec![0.25; 4], vec![4]);
    let shared = input.exp();
    let graph: TensorGraph<f32> = (shared.clone().log() + shared.relu()).into();
    let node_count = graph.graph.node_count();
    let edge_count = graph.graph.edge_count();

    let plan = ExecutionPlan::build(&graph).unwrap();
    assert_eq!(plan.regions.len(), 1);
    assert_eq!(plan.regions[0].members.len(), 4);
    assert_eq!(plan.regions[0].inputs.len(), 1);
    assert_eq!(plan.regions[0].outputs.len(), 1);
    assert_eq!(graph.graph.node_count(), node_count);
    assert_eq!(graph.graph.edge_count(), edge_count);
}

#[test]
fn rank_two_matmul_claims_same_shape_pointwise_epilogue() {
    let lhs = TensorExpr::constant(vec![0.25; 4 * 8], vec![4, 8]);
    let rhs = TensorExpr::constant(vec![0.5; 8 * 6], vec![8, 6]);
    let bias = TensorExpr::constant(vec![0.1; 4 * 6], vec![4, 6]);
    let graph: TensorGraph<f32> = (lhs.matmul(rhs) + bias).relu().into();

    let plan = ExecutionPlan::build(&graph).unwrap();
    assert!(plan.regions.is_empty());
    assert_eq!(plan.matmul_regions.len(), 1);
    assert_eq!(plan.matmul_regions[0].epilogue_operations.len(), 2);
    assert_eq!(plan.matmul_regions[0].members.len(), 3);
    assert_eq!(
        plan.steps
            .iter()
            .filter(|step| matches!(step.action, PlanAction::MatMulRegion(0)))
            .count(),
        1
    );
}

#[test]
fn standalone_matmul_uses_batch_dispatch_zero_k_keeps_fallback() {
    let standalone: TensorGraph<f32> = TensorExpr::constant(vec![0.25; 2 * 3], vec![2, 3])
        .matmul(TensorExpr::constant(vec![0.5; 3 * 4], vec![3, 4]))
        .into();
    let standalone_plan = ExecutionPlan::build(&standalone).unwrap();
    assert_eq!(standalone_plan.matmul_regions.len(), 1);
    assert!(
        standalone_plan.matmul_regions[0]
            .epilogue_operations
            .is_empty()
    );

    let batched: TensorGraph<f32> = TensorExpr::constant(vec![0.25; 2 * 2 * 3], vec![2, 2, 3])
        .matmul(TensorExpr::constant(vec![0.5; 2 * 3 * 4], vec![2, 3, 4]))
        .relu()
        .into();
    assert_eq!(
        ExecutionPlan::build(&batched).unwrap().matmul_regions.len(),
        1
    );

    let zero_k: TensorGraph<f32> = TensorExpr::constant(Vec::new(), vec![2, 0])
        .matmul(TensorExpr::constant(Vec::new(), vec![0, 4]))
        .relu()
        .into();
    assert!(
        ExecutionPlan::build(&zero_k)
            .unwrap()
            .matmul_regions
            .is_empty()
    );
}

#[test]
fn contraction_cycle_refinement_retains_safe_batched_epilogues() {
    let input = TensorExpr::constant(vec![0.25; 3 * 2 * 2], vec![3, 2, 2]);
    let weight = || TensorExpr::constant(vec![0.5; 4], vec![2, 2]);
    let hidden = input.matmul(weight()).exp();
    let graph: TensorGraph<f32> = (hidden.clone() + hidden.matmul(weight())).into();
    let order = graph.toposort();
    let (matmuls, _) = form_matmul_regions(&graph, &order, &HashSet::new(), usize::MAX).unwrap();
    let error = ExecutionPlan::build_with_regions(
        &graph,
        &order,
        Vec::new(),
        Vec::new(),
        matmuls,
        order.last().copied(),
    )
    .unwrap_err();
    assert_eq!(
        error.downcast_ref::<FusionPlanError>(),
        Some(&FusionPlanError::ContractionCycle)
    );
    let plan = ExecutionPlan::build(&graph).unwrap();
    assert_eq!(plan.matmul_regions().len(), 2);
    assert!(
        plan.matmul_regions()
            .iter()
            .any(|region| !region.epilogue_operations.is_empty())
    );
}

#[test]
fn batched_matmul_grid_limit_keeps_per_matrix_fallback() {
    let lhs = TensorExpr::constant(vec![0.25; 65536], vec![65536, 1, 1]);
    let rhs = TensorExpr::constant(vec![0.5], vec![1, 1]);
    let graph: TensorGraph<f32> = lhs.matmul(rhs).relu().into();
    assert_eq!(
        ExecutionPlan::build(&graph).unwrap().matmul_regions().len(),
        1
    );
    let plan = ExecutionPlan::build_for(&graph, ReductionMode::Strict, &TestTarget).unwrap();
    assert!(plan.matmul_regions().is_empty());
    assert_eq!(plan.matmul_schedules().len(), 1);
}

#[test]
fn large_pointwise_chain_splits_at_resource_limit() {
    let mut expression = TensorExpr::constant(vec![0.25; 4], vec![4]);
    for _ in 0..130 {
        expression = expression.relu();
    }
    let graph: TensorGraph<f32> = expression.into();

    let plan = ExecutionPlan::build(&graph).unwrap();
    let sizes: Vec<_> = plan
        .regions
        .iter()
        .map(|region| region.members.len())
        .collect();
    assert_eq!(sizes, vec![64, 64, 2]);
}

#[test]
fn reduction_region_claims_producer_and_reduced_epilogue() {
    let input = TensorExpr::constant(vec![0.25; 8], vec![2, 4]);
    let graph: TensorGraph<f32> = input.relu().exp().reduce_sum(1).log().into();

    let plan = ExecutionPlan::build(&graph).unwrap();
    assert!(plan.regions.is_empty());
    assert_eq!(plan.reduction_regions.len(), 1);
    let region = &plan.reduction_regions[0];
    assert_eq!(region.producer_operations.len(), 2);
    assert_eq!(region.epilogue_operations.len(), 1);
    assert_eq!(region.members.len(), 4);
    assert!(
        plan.steps
            .iter()
            .any(|step| matches!(step.action, PlanAction::ReductionRegion(0)))
    );
}

#[test]
fn serial_full_epilogue_stops_at_one_warp() {
    for (width, expected_full_epilogue_operations) in [(32, 1), (33, 0)] {
        let input = TensorExpr::constant(vec![0.25; 2 * width], vec![2, width]);
        let producer = input.exp();
        let sum = producer.clone().reduce_sum(1).broadcast(vec![2, width]);
        let graph: TensorGraph<f32> = (producer / sum).into();

        let plan = ExecutionPlan::build(&graph).unwrap();
        assert_eq!(plan.reduction_regions.len(), 1);
        assert_eq!(
            plan.reduction_regions[0].full_epilogue_operations.len(),
            expected_full_epilogue_operations
        );
    }
}

#[test]
fn large_reduction_keeps_full_epilogue_parallel() {
    let input = TensorExpr::constant(vec![0.25; 128], vec![2, 64]);
    let producer = input.exp();
    let sum = producer.clone().reduce_sum(1).broadcast(vec![2, 64]);
    let graph: TensorGraph<f32> = (producer / sum).into();

    let plan = ExecutionPlan::build(&graph).unwrap();
    assert_eq!(plan.reduction_regions.len(), 1);
    assert!(
        plan.reduction_regions[0]
            .full_epilogue_operations
            .is_empty()
    );
    assert!(plan.steps.iter().any(|step| {
        step.operation == "BroadcastAxis" && step.action == PlanAction::VirtualView
    }));
    assert!(
        plan.steps
            .iter()
            .any(|step| matches!(step.action, PlanAction::PointwiseRegion(_))
                && step.shape == vec![2, 64])
    );
}

#[test]
fn cooperative_mode_selects_subgroup_schedule_without_changing_strict_default() {
    let input = TensorExpr::constant(vec![0.25; 2 * 64], vec![2, 64]);
    let graph: TensorGraph<f32> = input.exp().reduce_sum(1).into();

    let strict = ExecutionPlan::build(&graph).unwrap();
    assert_eq!(
        strict.reduction_regions[0].schedule,
        ReductionSchedule::Serial
    );

    let cooperative =
        ExecutionPlan::build_with_reduction_mode(&graph, ReductionMode::DeterministicTree).unwrap();
    assert_eq!(
        cooperative.reduction_regions[0].schedule,
        ReductionSchedule::Subgroup {
            width: TEST_SUBGROUP_WIDTH
        }
    );
}

#[test]
fn cooperative_mode_selects_block_at_extent_boundary() {
    for (width, expected) in [
        (
            TEST_BLOCK_THRESHOLD - 1,
            ReductionSchedule::Subgroup {
                width: TEST_SUBGROUP_WIDTH,
            },
        ),
        (
            TEST_BLOCK_THRESHOLD,
            ReductionSchedule::Block {
                threads: TEST_BLOCK_THREADS,
            },
        ),
    ] {
        let input = TensorExpr::constant(vec![0.25; 2 * width], vec![2, width]);
        let graph: TensorGraph<f32> = input.exp().reduce_sum(1).into();
        let plan =
            ExecutionPlan::build_with_reduction_mode(&graph, ReductionMode::DeterministicTree)
                .unwrap();
        assert_eq!(plan.reduction_regions[0].schedule, expected);
    }
}

#[test]
fn cooperative_mode_fuses_full_epilogue_without_changing_subgroup_tree() {
    let width = 64;
    let input = TensorExpr::constant(vec![0.25; 2 * width], vec![2, width]);
    let producer = input.exp();
    let sum = producer.clone().reduce_sum(1).broadcast(vec![2, width]);
    let graph: TensorGraph<f32> = (producer / sum).into();
    let plan =
        ExecutionPlan::build_with_reduction_mode(&graph, ReductionMode::DeterministicTree).unwrap();

    assert_eq!(plan.reduction_regions.len(), 1);
    assert_eq!(
        plan.reduction_regions[0].schedule,
        ReductionSchedule::Subgroup {
            width: TEST_SUBGROUP_WIDTH
        }
    );
    assert_eq!(plan.reduction_regions[0].full_epilogue_operations.len(), 1);
}

#[test]
fn cooperative_mode_rejects_expensive_full_epilogue() {
    let width = TEST_BLOCK_THRESHOLD;
    let input = TensorExpr::constant(vec![0.25; 2 * width], vec![2, width]);
    let producer = input.exp();
    let sum = producer.clone().reduce_sum(1).broadcast(vec![2, width]);
    let graph: TensorGraph<f32> = (producer / sum).relu().exp().into();
    let plan =
        ExecutionPlan::build_with_reduction_mode(&graph, ReductionMode::DeterministicTree).unwrap();

    assert_eq!(plan.reduction_regions.len(), 1);
    assert!(
        plan.reduction_regions[0]
            .full_epilogue_operations
            .is_empty()
    );
    assert!(
        plan.steps
            .iter()
            .any(|step| matches!(step.action, PlanAction::PointwiseRegion(_)))
    );
}

#[test]
fn cooperative_reduction_tree_survives_pointwise_fusion_budget() {
    let mut producer = TensorExpr::<f32>::input("x", vec![2, 32]);
    for _ in 0..=MAX_POINTWISE_REGION_OPS {
        producer = -producer;
    }
    let graph: TensorGraph<f32> = producer.reduce_sum(1).into();
    for mode in [ReductionMode::DeterministicTree, ReductionMode::Online] {
        let plan = ExecutionPlan::build_with_reduction_mode(&graph, mode).unwrap();
        let [region] = plan.reduction_regions.as_slice() else {
            panic!("over-budget pointwise work lost the cooperative reduction");
        };
        assert_eq!(region.schedule, ReductionSchedule::Subgroup { width: 32 });
        assert!(region.producer_operations.is_empty());
    }
    let strict = ExecutionPlan::build(&graph).unwrap();
    assert!(strict.reduction_regions.is_empty());
    assert!(strict.steps.iter().any(|step| {
        step.action == PlanAction::Kernel
            && matches!(graph[step.node], TensorGraphNode::ReduceAxis { .. })
    }));
}

#[test]
fn over_budget_reduction_keeps_extent_selected_tree() {
    let mut producer = TensorExpr::<f32>::input("x", vec![2, 64]);
    for _ in 0..=MAX_POINTWISE_REGION_OPS {
        producer = -producer;
    }
    let denominator = producer.clone().reduce_sum(1).broadcast(vec![2, 64]);
    let graph: TensorGraph<f32> = (producer / denominator).into();
    let plan =
        ExecutionPlan::build_with_reduction_mode(&graph, ReductionMode::DeterministicTree).unwrap();
    let [region] = plan.reduction_regions.as_slice() else {
        panic!("over-budget full epilogue lost its reduction anchor");
    };
    assert_eq!(
        region.schedule,
        ReductionSchedule::Subgroup {
            width: TEST_SUBGROUP_WIDTH
        }
    );
    assert!(region.producer_operations.is_empty());
    assert!(region.full_epilogue_operations.is_empty());
    assert!(region.broadcast_members.is_empty());
}

#[test]
fn cooperative_reduction_schedule_depends_only_on_axis_extent() {
    for mode in [ReductionMode::DeterministicTree, ReductionMode::Online] {
        for width in [31, 32, 33, 64, 255, 256] {
            let expected = if width >= TEST_BLOCK_THRESHOLD {
                ReductionSchedule::Block {
                    threads: TEST_BLOCK_THREADS,
                }
            } else if width >= TEST_SUBGROUP_WIDTH as usize {
                ReductionSchedule::Subgroup {
                    width: TEST_SUBGROUP_WIDTH,
                }
            } else {
                ReductionSchedule::Serial
            };
            for (axis, shape) in [(0, vec![width, 2]), (1, vec![2, width])] {
                for full_epilogue in [false, true] {
                    let input = TensorExpr::<f32>::input("x", shape.clone());
                    let sum = input.reduce_sum(axis);
                    let output = if full_epilogue {
                        -sum.broadcast(shape.clone())
                    } else {
                        sum
                    };
                    let graph: TensorGraph<f32> = output.into();
                    let plan = ExecutionPlan::build_with_reduction_mode(&graph, mode).unwrap();
                    let [region] = plan.reduction_regions.as_slice() else {
                        panic!("missing reduction: mode={mode:?}, width={width}, axis={axis}");
                    };
                    assert_eq!(
                        region.schedule, expected,
                        "width={width}, axis={axis}, full={full_epilogue}"
                    );
                    assert_eq!(
                        region.full_epilogue_operations.len(),
                        usize::from(full_epilogue)
                    );
                }
            }
        }
    }
}

#[test]
fn contract_slices_read_strided_physical_sources_in_both_operands() -> Result<()> {
    let lhs = TensorExpr::input("lhs", vec![2, 64, 768])
        .narrow(2, 256, 256)
        .reshape(vec![2, 64, 8, 32])
        .permute(vec![0, 2, 1, 3]);
    let rhs = TensorExpr::input("rhs", vec![2, 64, 512])
        .narrow(2, 0, 256)
        .reshape(vec![2, 64, 8, 32])
        .permute(vec![0, 2, 3, 1]);
    let graph: TensorGraph<half::bf16> = lhs.matmul(rhs).into();
    let plan = ExecutionPlan::build(&graph)?;
    assert_eq!(
        plan.steps()
            .iter()
            .filter(|s| s.materialize && !matches!(s.action, PlanAction::Upload))
            .count(),
        1
    );
    let region = &plan.matmul_regions()[0];
    let [a, b] = region.inputs.as_slice() else {
        panic!("expected two operands")
    };
    assert_eq!(a.source_shape, [2, 64, 768]);
    assert_eq!(b.source_shape, [2, 64, 512]);
    for batch in 0..2 {
        for h in 0..8 {
            for row in [0, 1, 37, 63] {
                for col in [0, 1, 17, 31] {
                    assert_eq!(
                        a.tensor.source_index(&[batch, h, row, col])?,
                        [batch, row, 256 + h * 32 + col]
                    );
                    assert_eq!(
                        b.tensor.source_index(&[batch, h, col, row])?,
                        [batch, row, h * 32 + col]
                    );
                }
            }
        }
    }
    let mut tiles = plan.lower(&graph)?;
    tiles.optimize_indices()?;
    Ok(())
}

#[test]
fn contraction_slice_with_materialized_consumer_stays_physical() -> Result<()> {
    let x = TensorExpr::input("x", vec![32, 64]).narrow(1, 7, 32);
    let y = TensorExpr::input("y", vec![32, 32]);
    let graph: TensorGraph<f32> = TensorExpr::concat(&[x.clone(), x.matmul(y)], 1).into();
    let plan = ExecutionPlan::build(&graph)?;
    let slice = plan
        .steps()
        .iter()
        .find(|s| matches!(graph[s.node], TensorGraphNode::Narrow { .. }))
        .unwrap();
    assert_eq!(slice.action, PlanAction::Kernel);
    assert_eq!(plan.matmul_regions()[0].inputs[0].source_shape, [32, 32]);
    Ok(())
}
