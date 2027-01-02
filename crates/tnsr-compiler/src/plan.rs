#[cfg(test)]
use crate::{MatMulCapabilities, MatMulPrecision};
mod cycles;
mod fusion;
pub(crate) mod fusion_features;
mod online;
mod views;
pub use fusion::{FusionAlternative, FusionAlternativeKind, FusionDecision, FusionPolicy};
pub use fusion_features::ExecutionFlavor;

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt::{self, Display};

use anyhow::{Context, Result};
use petgraph::Direction;
use petgraph::algo::toposort;
use petgraph::graph::Graph;
use petgraph::unionfind::UnionFind;
use petgraph::visit::EdgeRef;

use crate::graph::{NodeIndex, TensorGraph, TensorGraphNode};
use crate::tensor::Shape;
use crate::tile::{
    FusionRegion, MatMulRegion, MatMulSchedule, ReductionRegion, ReductionSchedule, VirtualTensor,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FusionPlanError {
    ContractionCycle,
}

impl Display for FusionPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ContractionCycle => {
                formatter.write_str("fusion plan contraction contains a cycle")
            }
        }
    }
}

impl Error for FusionPlanError {}

const MAX_POINTWISE_REGION_OPS: usize = 64;
const MAX_VIRTUAL_INDEX_OPS: usize = 64;
const MAX_NON_IDENTITY_VIRTUAL_FANOUT: usize = 2;
// A full-shape epilogue is evaluated serially by each output-fiber thread.
// Recomputing more than one warp of elements this way regresses normalization
// workloads; larger axes keep their broadcast-back epilogue parallel until a
// warp/block reduction schedule is available.
const MAX_SERIAL_FULL_EPILOGUE_AXIS: usize = 32;
const MAX_COOPERATIVE_FULL_EPILOGUE_OPS: usize = 2;
const MAX_MATMUL_EPILOGUE_OPS: usize = 16;

/// Floating-point ordering policy used when planning reductions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReductionMode {
    /// Preserve the existing increasing-index accumulation order.
    #[default]
    Strict,
    /// Permit fixed warp/block trees for eligible reductions, including
    /// small F32 convolution weight gradients with long reduction axes.
    DeterministicTree,
    /// Allow online normalization rewrites as well as deterministic trees.
    /// Results are numerically equivalent, rather than bitwise identical.
    Online,
}

/// Physical action used to produce values in an execution plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanAction {
    Upload,
    Kernel,
    DeviceCopy,
    VirtualView,
    PointwiseRegion(usize),
    ReductionRegion(usize),
    MatMulRegion(usize),
    OnlineRegion(usize),
}

/// One physical step in an execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanStep {
    /// Representative node retained for diagnostics and single-node dispatch.
    pub node: NodeIndex,
    pub members: Vec<NodeIndex>,
    pub inputs: Vec<NodeIndex>,
    pub outputs: Vec<NodeIndex>,
    pub output_shapes: Vec<Shape>,
    pub operation: &'static str,
    pub shape: Shape,
    pub action: PlanAction,
    pub materialize: bool,
    pub release_after: Vec<NodeIndex>,
    pub virtual_outputs: Vec<VirtualTensor>,
    /// Composed access map to apply when a virtual view is materialized.
    pub materialized_view: Option<VirtualTensor>,
}

/// Physical steps, value lifetimes and kernel schedules for a tensor graph.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutionPlan {
    steps: Vec<PlanStep>,
    value_locations: HashMap<NodeIndex, (usize, usize)>,
    regions: Vec<FusionRegion>,
    reduction_regions: Vec<ReductionRegion>,
    matmul_regions: Vec<MatMulRegion>,
    online_regions: Vec<crate::tile::OnlineRegion>,
    matmul_schedules: HashMap<NodeIndex, MatMulSchedule>,
    graph_output: Option<NodeIndex>,
    fusion_decisions: Vec<FusionDecision>,
}

#[derive(Debug, Clone, Copy)]
enum PlanUnit {
    Node(NodeIndex),
    Region(usize),
    ReductionRegion(usize),
    MatMulRegion(usize),
}

impl ExecutionPlan {
    /// Partition a graph in strict order without a target batch limit.
    pub fn build<D: crate::tile::TileDType, G>(graph: &TensorGraph<D, G>) -> Result<Self> {
        Self::build_for(graph, ReductionMode::Strict, &crate::Portable)
    }

    /// Discover regions and repair cycles before target scheduling and scoring.
    /// For online mode, call [Self::fuse_online] after partition selection.
    pub fn build_for<D: crate::tile::TileDType, G>(
        graph: &TensorGraph<D, G>,
        reduction_mode: ReductionMode,
        target: &dyn crate::PlanningTarget,
    ) -> Result<Self> {
        let order = graph.toposort();
        let graph_output = order.last().copied();
        let (reduction_regions, mut claimed) =
            form_reduction_regions(graph, &order, reduction_mode, target)?;
        let (matmul_regions, matmul_claimed) =
            form_matmul_regions(graph, &order, &claimed, target.max_matmul_batch())?;
        claimed.extend(matmul_claimed);
        let regions = form_pointwise_regions(graph, &order, &claimed)?;
        let mut plan = Self::build_refining_regions(
            graph,
            &order,
            regions,
            reduction_regions,
            matmul_regions,
            graph_output,
        )?;
        // Cycle repair can rebuild regions. Schedule the surviving anchors once.
        for region in &mut plan.matmul_regions {
            region.schedule = target.matrix_schedule(region.m, region.n, region.k, D::TILE_DTYPE);
        }
        for step in &plan.steps {
            if step.action == PlanAction::Kernel
                && matches!(graph[step.node], TensorGraphNode::MatMul { .. })
            {
                let inputs = graph.inputs(step.node);
                let shape = graph[step.node].shape();
                let lhs = graph[inputs[0]].shape();
                plan.matmul_schedules.insert(
                    step.node,
                    target.matrix_schedule(
                        shape[shape.len() - 2],
                        shape[shape.len() - 1],
                        lhs[lhs.len() - 1],
                        D::TILE_DTYPE,
                    ),
                );
            }
        }
        Ok(plan)
    }

    fn build_refining_regions<D: crate::tile::TileDType, G>(
        graph: &TensorGraph<D, G>,
        order: &[NodeIndex],
        mut regions: Vec<FusionRegion>,
        mut reduction_regions: Vec<ReductionRegion>,
        mut matmul_regions: Vec<MatMulRegion>,
        graph_output: Option<NodeIndex>,
    ) -> Result<Self> {
        for _ in 0..=order.len() {
            match Self::build_with_regions(
                graph,
                order,
                regions.clone(),
                reduction_regions.clone(),
                matmul_regions.clone(),
                graph_output,
            ) {
                Ok(plan) => return Ok(plan),
                Err(error) => {
                    let Some(conflicts) = error.downcast_ref::<cycles::CycleMembers>() else {
                        return Err(error);
                    };
                    if !cycles::refine(
                        graph,
                        order,
                        &conflicts.0,
                        &mut regions,
                        &mut reduction_regions,
                        &mut matmul_regions,
                    )? {
                        return Err(error);
                    }
                }
            }
        }
        anyhow::bail!("fusion cycle repair did not converge")
    }

    fn build_with_regions<D: crate::tile::TileDType, G>(
        graph: &TensorGraph<D, G>,
        order: &[NodeIndex],
        mut regions: Vec<FusionRegion>,
        mut reduction_regions: Vec<ReductionRegion>,
        mut matmul_regions: Vec<MatMulRegion>,
        graph_output: Option<NodeIndex>,
    ) -> Result<Self> {
        // Unfused pointwise kernels require contiguous arguments. Give a lone
        // consumer of a view the same indexed-input lowering as a fused region,
        // so broadcasts/permutations need not be materialized merely because
        // there is no second arithmetic operation to fuse. Singleton regions do
        // not contract graph edges and remain safe after cycle refinement.
        let claimed: HashSet<_> = regions
            .iter()
            .flat_map(|region| &region.members)
            .chain(reduction_regions.iter().flat_map(|region| &region.members))
            .chain(matmul_regions.iter().flat_map(|region| &region.members))
            .copied()
            .collect();
        for &node in order {
            let inputs = graph.inputs(node);
            if !claimed.contains(&node)
                && is_pointwise(&graph[node])
                && inputs
                    .iter()
                    .all(|&input| graph[input].shape() == graph[node].shape())
                && inputs.iter().any(|&input| {
                    matches!(
                        graph[input],
                        TensorGraphNode::Reshape { .. }
                            | TensorGraphNode::Flatten { .. }
                            | TensorGraphNode::Transpose { .. }
                            | TensorGraphNode::Permute { .. }
                            | TensorGraphNode::BroadcastAxis { .. }
                    )
                })
            {
                regions.push(FusionRegion::from_graph(graph, vec![node], vec![node])?);
            }
        }
        let mut node_to_region = HashMap::new();
        for (region_id, region) in regions.iter().enumerate() {
            for &member in &region.members {
                anyhow::ensure!(
                    node_to_region.insert(member, region_id).is_none(),
                    "pointwise fusion regions overlap at node {}",
                    member.index()
                );
            }
        }
        let mut node_to_reduction_region = HashMap::new();
        for (region_id, region) in reduction_regions.iter().enumerate() {
            for &member in &region.members {
                anyhow::ensure!(
                    !node_to_region.contains_key(&member),
                    "pointwise and reduction fusion regions overlap at node {}",
                    member.index()
                );
                anyhow::ensure!(
                    node_to_reduction_region.insert(member, region_id).is_none(),
                    "reduction fusion regions overlap at node {}",
                    member.index()
                );
            }
        }
        let mut node_to_matmul_region = HashMap::new();
        for (region_id, region) in matmul_regions.iter().enumerate() {
            for &member in &region.members {
                anyhow::ensure!(
                    !node_to_region.contains_key(&member)
                        && !node_to_reduction_region.contains_key(&member),
                    "matmul and existing fusion regions overlap at node {}",
                    member.index()
                );
                anyhow::ensure!(
                    node_to_matmul_region.insert(member, region_id).is_none(),
                    "matmul fusion regions overlap at node {}",
                    member.index()
                );
            }
        }

        let mut units = Vec::new();
        let mut region_units = HashMap::new();
        let mut reduction_region_units = HashMap::new();
        let mut matmul_region_units = HashMap::new();
        let mut node_units = HashMap::new();
        for &node in order {
            if let Some(&region_id) = node_to_region.get(&node) {
                region_units.entry(region_id).or_insert_with(|| {
                    let unit = units.len();
                    units.push(PlanUnit::Region(region_id));
                    unit
                });
            } else if let Some(&region_id) = node_to_reduction_region.get(&node) {
                reduction_region_units.entry(region_id).or_insert_with(|| {
                    let unit = units.len();
                    units.push(PlanUnit::ReductionRegion(region_id));
                    unit
                });
            } else if let Some(&region_id) = node_to_matmul_region.get(&node) {
                matmul_region_units.entry(region_id).or_insert_with(|| {
                    let unit = units.len();
                    units.push(PlanUnit::MatMulRegion(region_id));
                    unit
                });
            } else {
                let unit = units.len();
                units.push(PlanUnit::Node(node));
                node_units.insert(node, unit);
            }
        }

        let unit_for = |node: NodeIndex| -> usize {
            if let Some(region) = node_to_region.get(&node) {
                region_units[region]
            } else if let Some(region) = node_to_reduction_region.get(&node) {
                reduction_region_units[region]
            } else if let Some(region) = node_to_matmul_region.get(&node) {
                matmul_region_units[region]
            } else {
                node_units[&node]
            }
        };
        let mut quotient = Graph::<usize, ()>::new();
        let quotient_nodes: Vec<_> = (0..units.len())
            .map(|unit| quotient.add_node(unit))
            .collect();
        let mut quotient_edges = HashSet::new();
        for edge in graph.graph.edge_references() {
            let source = unit_for(edge.source());
            let target = unit_for(edge.target());
            if source != target && quotient_edges.insert((source, target)) {
                quotient.add_edge(quotient_nodes[source], quotient_nodes[target], ());
            }
        }
        let physical_order = toposort(&quotient, None).map_err(|_| {
            cycles::cycle_error(
                &quotient,
                &units,
                &regions,
                &reduction_regions,
                &matmul_regions,
            )
        })?;

        let virtual_view_path = virtual_view_paths(
            graph,
            order,
            &node_to_region,
            &node_to_reduction_region,
            &node_to_matmul_region,
            &matmul_regions,
        );
        let mut virtual_values: HashMap<NodeIndex, VirtualTensor> = HashMap::new();
        // Reshapes preserve contiguous storage even when their coordinate map
        // is not syntactically identity. Keep existing copy/primitive kernels
        // when the immediate logical input still has that storage order.
        let mut contiguous_values = HashSet::new();
        let mut steps = Vec::with_capacity(units.len());
        for unit_index in physical_order.into_iter().map(|node| quotient[node]) {
            match units[unit_index] {
                PlanUnit::Region(region_id) => {
                    let region = &mut regions[region_id];
                    for input in &mut region.inputs {
                        let tensor =
                            virtual_values.get(&input.node).cloned().unwrap_or_else(|| {
                                VirtualTensor::identity(
                                    input.node,
                                    graph[input.node].shape().clone(),
                                    D::TILE_DTYPE,
                                )
                            });
                        input.source_shape = graph[tensor.source].shape().clone();
                        input.tensor = tensor;
                    }
                    let outputs: Vec<_> = region.outputs.iter().map(|output| output.node).collect();
                    let virtual_outputs: Vec<_> = outputs
                        .iter()
                        .map(|&output| {
                            VirtualTensor::identity(output, region.shape.clone(), D::TILE_DTYPE)
                        })
                        .collect();
                    for output in &virtual_outputs {
                        virtual_values.insert(output.source, output.clone());
                        contiguous_values.insert(output.source);
                    }
                    steps.push(PlanStep {
                        node: *outputs.last().context("pointwise region has no outputs")?,
                        members: region.members.clone(),
                        inputs: region
                            .inputs
                            .iter()
                            .map(|input| input.tensor.source)
                            .collect(),
                        outputs,
                        output_shapes: region
                            .outputs
                            .iter()
                            .map(|_| region.shape.clone())
                            .collect(),
                        operation: "PointwiseRegion",
                        shape: region.shape.clone(),
                        action: PlanAction::PointwiseRegion(region_id),
                        materialize: true,
                        release_after: Vec::new(),
                        materialized_view: None,
                        virtual_outputs,
                    });
                }
                PlanUnit::ReductionRegion(region_id) => {
                    let region = &mut reduction_regions[region_id];
                    anyhow::ensure!(
                        region.outputs.len() == region.output_shapes.len(),
                        "reduction region {region_id} output metadata is inconsistent"
                    );
                    for input in &mut region.inputs {
                        let tensor =
                            virtual_values.get(&input.node).cloned().unwrap_or_else(|| {
                                VirtualTensor::identity(
                                    input.node,
                                    graph[input.node].shape().clone(),
                                    D::TILE_DTYPE,
                                )
                            });
                        input.source_shape = graph[tensor.source].shape().clone();
                        input.tensor = tensor;
                    }
                    let outputs: Vec<_> = region.outputs.iter().map(|output| output.node).collect();
                    let virtual_outputs: Vec<_> = outputs
                        .iter()
                        .map(|&output| {
                            VirtualTensor::identity(
                                output,
                                graph[output].shape().clone(),
                                D::TILE_DTYPE,
                            )
                        })
                        .collect();
                    for output in &virtual_outputs {
                        virtual_values.insert(output.source, output.clone());
                        contiguous_values.insert(output.source);
                    }
                    steps.push(PlanStep {
                        node: *outputs.last().context("reduction region has no outputs")?,
                        members: region.members.clone(),
                        inputs: region
                            .inputs
                            .iter()
                            .map(|input| input.tensor.source)
                            .collect(),
                        outputs,
                        output_shapes: region.output_shapes.clone(),
                        operation: "ReductionRegion",
                        shape: region.output_shape.clone(),
                        action: PlanAction::ReductionRegion(region_id),
                        materialize: true,
                        release_after: Vec::new(),
                        materialized_view: None,
                        virtual_outputs,
                    });
                }
                PlanUnit::MatMulRegion(region_id) => {
                    let region = &mut matmul_regions[region_id];
                    for input in &mut region.inputs {
                        let tensor =
                            virtual_values.get(&input.node).cloned().unwrap_or_else(|| {
                                VirtualTensor::identity(
                                    input.node,
                                    graph[input.node].shape().clone(),
                                    D::TILE_DTYPE,
                                )
                            });
                        input.source_shape = graph[tensor.source].shape().clone();
                        input.tensor = tensor;
                    }
                    let outputs: Vec<_> = region.outputs.iter().map(|output| output.node).collect();
                    let virtual_outputs: Vec<_> = outputs
                        .iter()
                        .map(|&output| {
                            VirtualTensor::identity(
                                output,
                                region.output_shape.clone(),
                                D::TILE_DTYPE,
                            )
                        })
                        .collect();
                    for output in &virtual_outputs {
                        virtual_values.insert(output.source, output.clone());
                        contiguous_values.insert(output.source);
                    }
                    steps.push(PlanStep {
                        node: *outputs.last().context("matmul region has no outputs")?,
                        members: region.members.clone(),
                        inputs: region
                            .inputs
                            .iter()
                            .map(|input| input.tensor.source)
                            .collect(),
                        outputs,
                        output_shapes: region
                            .outputs
                            .iter()
                            .map(|_| region.output_shape.clone())
                            .collect(),
                        operation: "MatMulRegion",
                        shape: region.output_shape.clone(),
                        action: PlanAction::MatMulRegion(region_id),
                        materialize: true,
                        release_after: Vec::new(),
                        materialized_view: None,
                        virtual_outputs,
                    });
                }
                PlanUnit::Node(node_index) => {
                    let node = &graph[node_index];
                    let inputs = graph.inputs(node_index);
                    let mut action = node_action(node, node_index, &virtual_view_path);
                    let input_contiguous = inputs
                        .first()
                        .is_some_and(|input| contiguous_values.contains(input));
                    let input_view = || {
                        let input = inputs.first().context("view operation has no input")?;
                        virtual_values
                            .get(input)
                            .context("view input has no virtual tensor")
                    };
                    let view_output = match node {
                        TensorGraphNode::Reshape { shape } | TensorGraphNode::Flatten { shape } => {
                            input_view()?.reshape(shape.clone())?
                        }
                        TensorGraphNode::Transpose { shape } => {
                            let mut axes: Vec<usize> = (0..shape.len()).collect();
                            let rank = axes.len();
                            anyhow::ensure!(rank >= 2, "transpose plan requires rank >= 2");
                            axes.swap(rank - 2, rank - 1);
                            input_view()?.permute(&axes)?
                        }
                        TensorGraphNode::Narrow { axis, start, shape } => input_view()?.narrow(
                            *axis,
                            *start,
                            *shape.get(*axis).context("slice axis out of bounds")?,
                        )?,
                        TensorGraphNode::Permute { axes, .. } => input_view()?.permute(axes)?,
                        TensorGraphNode::BroadcastAxis { axis, shape } => {
                            input_view()?.broadcast_axis(*axis, shape[*axis])?
                        }
                        _ => VirtualTensor::identity(
                            node_index,
                            node.shape().clone(),
                            if matches!(node, TensorGraphNode::IndexSource { .. }) {
                                crate::tile::DType::U32
                            } else {
                                D::TILE_DTYPE
                            },
                        ),
                    };
                    let consumer_regions: HashSet<_> = graph
                        .graph
                        .neighbors_directed(node_index, Direction::Outgoing)
                        .filter_map(|consumer| node_to_region.get(&consumer).copied())
                        .collect();
                    let consumer_count = if consumer_regions.is_empty() {
                        graph
                            .graph
                            .neighbors_directed(node_index, Direction::Outgoing)
                            .count()
                    } else {
                        consumer_regions.len()
                    };
                    let mut expensive_reduction_access = false;
                    if !view_output.access.is_identity() {
                        for region_id in graph
                            .graph
                            .neighbors_directed(node_index, Direction::Outgoing)
                            .filter_map(|consumer| node_to_reduction_region.get(&consumer))
                        {
                            let region = &reduction_regions[*region_id];
                            if region.input_shape[region.axis] > MAX_SERIAL_FULL_EPILOGUE_AXIS
                                || views::reduction_lane_stride_worsens(
                                    &view_output,
                                    graph[view_output.source].shape(),
                                    region.axis,
                                    region.schedule,
                                )?
                            {
                                expensive_reduction_access = true;
                                break;
                            }
                        }
                    }
                    if action == PlanAction::VirtualView
                        && consumer_count != 0
                        && (expensive_reduction_access
                            || view_output.access.operation_count() > MAX_VIRTUAL_INDEX_OPS
                            || (!view_output.access.is_identity()
                                && consumer_count > MAX_NON_IDENTITY_VIRTUAL_FANOUT))
                    {
                        action = PlanAction::Kernel;
                    }
                    let is_view = matches!(
                        node,
                        TensorGraphNode::Narrow { .. }
                            | TensorGraphNode::Reshape { .. }
                            | TensorGraphNode::Flatten { .. }
                            | TensorGraphNode::Transpose { .. }
                            | TensorGraphNode::Permute { .. }
                            | TensorGraphNode::BroadcastAxis { .. }
                    );
                    let view_contiguous = (matches!(
                        node,
                        TensorGraphNode::Reshape { .. } | TensorGraphNode::Flatten { .. }
                    ) && input_contiguous)
                        || (view_output.shape == *graph[view_output.source].shape()
                            && view_output.access.is_identity());
                    let materialized_view =
                        (is_view && action == PlanAction::Kernel && !input_contiguous)
                            .then(|| view_output.clone());
                    let inputs = materialized_view
                        .as_ref()
                        .map_or(inputs, |view| vec![view.source]);
                    let virtual_output = if action == PlanAction::VirtualView {
                        view_output
                    } else {
                        VirtualTensor::identity(
                            node_index,
                            node.shape().clone(),
                            if matches!(node, TensorGraphNode::IndexSource { .. }) {
                                crate::tile::DType::U32
                            } else {
                                D::TILE_DTYPE
                            },
                        )
                    };
                    virtual_values.insert(node_index, virtual_output.clone());
                    if action != PlanAction::VirtualView || view_contiguous {
                        contiguous_values.insert(node_index);
                    }
                    steps.push(PlanStep {
                        node: node_index,
                        members: vec![node_index],
                        inputs,
                        outputs: vec![node_index],
                        output_shapes: vec![node.shape().clone()],
                        operation: node.name(),
                        shape: node.shape().clone(),
                        action,
                        materialize: action != PlanAction::VirtualView,
                        release_after: Vec::new(),
                        virtual_outputs: vec![virtual_output],
                        materialized_view,
                    });
                }
            }
        }
        assign_plan_liveness(graph, &mut steps);
        let mut plan = Self {
            steps,
            value_locations: HashMap::new(),
            regions,
            reduction_regions,
            matmul_regions,
            matmul_schedules: HashMap::new(),
            online_regions: Vec::new(),
            graph_output,
            fusion_decisions: Vec::new(),
        };
        plan.index_values();
        Ok(plan)
    }

    pub fn steps(&self) -> &[PlanStep] {
        &self.steps
    }

    pub fn regions(&self) -> &[FusionRegion] {
        &self.regions
    }

    pub fn reduction_regions(&self) -> &[ReductionRegion] {
        &self.reduction_regions
    }

    pub fn matmul_schedules(&self) -> &HashMap<NodeIndex, MatMulSchedule> {
        &self.matmul_schedules
    }

    pub fn matmul_regions(&self) -> &[MatMulRegion] {
        &self.matmul_regions
    }

    pub fn graph_output(&self) -> Option<NodeIndex> {
        self.graph_output
    }

    pub fn virtual_value(&self, node: NodeIndex) -> Option<&VirtualTensor> {
        let &(step, output) = self.value_locations.get(&node)?;
        self.steps[step].virtual_outputs.get(output)
    }

    pub fn value_shape(&self, node: NodeIndex) -> Option<&Shape> {
        let &(step, output) = self.value_locations.get(&node)?;
        self.steps[step].output_shapes.get(output)
    }

    /// Locate a producer and its output slot without exposing the index.
    pub fn producer(&self, node: NodeIndex) -> Option<(&PlanStep, usize)> {
        let &(step, output) = self.value_locations.get(&node)?;
        Some((self.steps.get(step)?, output))
    }

    /// Backends may reschedule matrix operations without editing graph membership.
    pub fn standalone_schedules_mut(
        &mut self,
    ) -> impl Iterator<Item = (NodeIndex, &mut MatMulSchedule)> {
        self.matmul_schedules
            .iter_mut()
            .map(|(&node, schedule)| (node, schedule))
    }

    pub fn standalone_schedule_mut(&mut self, node: NodeIndex) -> Option<&mut MatMulSchedule> {
        self.matmul_schedules.get_mut(&node)
    }

    pub fn region_schedule_mut(&mut self, id: usize) -> Option<&mut MatMulSchedule> {
        self.matmul_regions.get_mut(id).map(|r| &mut r.schedule)
    }

    /// Apply a scheduling adjustment to both standalone and fused matrix operations.
    pub fn matrix_schedules_mut(&mut self) -> impl Iterator<Item = &mut MatMulSchedule> {
        self.matmul_schedules
            .values_mut()
            .chain(self.matmul_regions.iter_mut().map(|r| &mut r.schedule))
    }

    /// Only the column policy can change after the reduction tree has been chosen.
    pub fn column_policy_mut(
        &mut self,
        id: usize,
    ) -> Option<&mut crate::tile::ColumnReductionPolicy> {
        self.reduction_regions
            .get_mut(id)
            .map(|r| &mut r.column_policy)
    }

    fn index_values(&mut self) {
        self.value_locations = self
            .steps
            .iter()
            .enumerate()
            .flat_map(|(step, plan)| {
                plan.outputs
                    .iter()
                    .enumerate()
                    .map(move |(output, &node)| (node, (step, output)))
            })
            .collect();
    }
}

fn virtual_view_paths<D: crate::tile::TileDType, G>(
    graph: &TensorGraph<D, G>,
    order: &[NodeIndex],
    node_to_region: &HashMap<NodeIndex, usize>,
    node_to_reduction_region: &HashMap<NodeIndex, usize>,
    node_to_matmul_region: &HashMap<NodeIndex, usize>,
    matmul_regions: &[MatMulRegion],
) -> HashMap<NodeIndex, bool> {
    let mut trailing = HashMap::new();
    // Slices can have a different element count from their bound storage.
    // Keep them virtual only along paths ending at indexed contraction loads.
    let mut operands = HashSet::new();
    for &node_index in order.iter().rev() {
        let is_view = matches!(
            graph[node_index],
            TensorGraphNode::Reshape { .. }
                | TensorGraphNode::Flatten { .. }
                | TensorGraphNode::Transpose { .. }
                | TensorGraphNode::Permute { .. }
                | TensorGraphNode::BroadcastAxis { .. }
        );
        let slice = matches!(graph[node_index], TensorGraphNode::Narrow { .. });
        if is_view || slice {
            let mut consumers = graph
                .graph
                .neighbors_directed(node_index, Direction::Outgoing)
                .peekable();
            if consumers.peek().is_some()
                && consumers.all(|n| {
                    operands.contains(&n)
                        || node_to_matmul_region.get(&n).is_some_and(|id| {
                            let r = &matmul_regions[*id];
                            r.inputs.iter().any(|i| {
                                i.node == node_index
                                    && (i.value == r.lhs_value || i.value == r.rhs_value)
                            })
                        })
                })
            {
                operands.insert(node_index);
            }
        }
        let consumers_accept_virtual = graph
            .graph
            .neighbors_directed(node_index, Direction::Outgoing)
            .all(|consumer| {
                node_to_region.contains_key(&consumer)
                    || node_to_reduction_region.contains_key(&consumer)
                    || node_to_matmul_region
                        .get(&consumer)
                        .is_some_and(|&region_id| {
                            let region = &matmul_regions[region_id];
                            region.inputs.iter().any(|input| input.node == node_index)
                        })
                    || trailing.get(&consumer) == Some(&true)
            });
        trailing.insert(
            node_index,
            (is_view && consumers_accept_virtual) || (slice && operands.contains(&node_index)),
        );
    }
    trailing
}

fn node_action<D: crate::tile::TileDType>(
    node: &TensorGraphNode<D>,
    node_index: NodeIndex,
    virtual_view_path: &HashMap<NodeIndex, bool>,
) -> PlanAction {
    match node {
        TensorGraphNode::Constant { .. }
        | TensorGraphNode::IndexSource { .. }
        | TensorGraphNode::Input { .. }
        | TensorGraphNode::Parameter { .. } => PlanAction::Upload,
        TensorGraphNode::Reshape { .. } | TensorGraphNode::Flatten { .. } => {
            PlanAction::VirtualView
        }
        TensorGraphNode::Transpose { .. }
        | TensorGraphNode::Permute { .. }
        | TensorGraphNode::BroadcastAxis { .. }
        | TensorGraphNode::Narrow { .. }
            if virtual_view_path[&node_index] =>
        {
            PlanAction::VirtualView
        }
        _ => PlanAction::Kernel,
    }
}

fn assign_plan_liveness<D: crate::tile::TileDType, G>(
    graph: &TensorGraph<D, G>,
    steps: &mut [PlanStep],
) {
    let pinned: HashSet<_> = graph
        .graph
        .node_indices()
        .filter(|&node| {
            graph
                .graph
                .neighbors_directed(node, Direction::Outgoing)
                .next()
                .is_none()
        })
        .collect();
    let mut last_use = HashMap::new();
    for (position, step) in steps.iter().enumerate() {
        for &output in &step.outputs {
            last_use.entry(output).or_insert(position);
        }
        for &input in &step.inputs {
            last_use.insert(input, position);
        }
    }
    for (&value, &position) in &last_use {
        if !pinned.contains(&value) {
            steps[position].release_after.push(value);
        }
    }
    for step in steps {
        step.release_after.sort_by_key(|node| node.index());
    }
}

mod regions;
use regions::*;
#[cfg(test)]
mod tests;
