//! NVIDIA scheduling and dispatch policies layered on the shared graph compiler.
use crate::graph::{NodeIndex, TensorGraph};
use crate::tensor::Shape;
use crate::tile::{
    FusionRegion, MatMulCapabilities, MatMulPipeline, MatMulPrecision, MatMulRegion,
    MatMulResources, MatMulSchedule, MatMulSharedLayout, ReductionRegion, ReductionSchedule,
    VirtualTensor,
};
use crate::tile::{OnlineRegion, TileDType};
use anyhow::{Context, Result};
use std::collections::{HashMap, HashSet};
pub use tnsr_compiler::{
    ExecutionFlavor as PtxExecutionFlavor, FusionAlternative, FusionAlternativeKind,
    FusionDecision, FusionPolicy as PtxFusionPolicy, PlanAction as PtxPlanAction,
    PlanStep as PtxPlanStep, ReductionMode as PtxReductionMode,
};
use tnsr_compiler::{ExecutionPlan, PlanningTarget};
use tnsr_compiler::{FusionFeatures, FusionScorer};

/// Dispatch constraints shared by the current PTX targets.
pub struct PtxDispatch;
impl PlanningTarget for PtxDispatch {
    fn max_matmul_batch(&self) -> usize {
        // Each matrix occupies one CUDA grid.z plane.
        65535
    }

    fn matrix_schedule(
        &self,
        m: usize,
        n: usize,
        k: usize,
        storage: crate::tile::DType,
    ) -> MatMulSchedule {
        // Preserve the initial PTX schedule. The executor refines it against
        // actual device capabilities and the requested precision before scoring.
        MatMulSchedule::select_for_dtype(
            m,
            n,
            k,
            storage,
            MatMulCapabilities {
                tf32: true,
                f16: false,
                bf16: false,
            },
            MatMulPrecision::AllowTf32,
        )
    }

    fn reduction_schedule(&self, extent: usize) -> ReductionSchedule {
        if extent >= 256 {
            ReductionSchedule::Block { threads: 128 }
        } else if extent >= 32 {
            ReductionSchedule::Subgroup { width: 32 }
        } else {
            ReductionSchedule::Serial
        }
    }
}

/// A graph partition with NVIDIA schedule choices retained for JIT fallback.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PtxExecutionPlan {
    plan: ExecutionPlan,
    medium_matmul_nodes: HashMap<NodeIndex, usize>,
    medium_matmul_regions: HashMap<usize, usize>,
    large_matmul_nodes: HashMap<NodeIndex, usize>,
    large_matmul_regions: HashMap<usize, usize>,
    batched_attention_matmul_regions:
        HashMap<usize, (crate::tile::AttentionTileRole, MatMulSchedule)>,
    ordinary_four_warp_nodes: HashMap<NodeIndex, (MatMulSchedule, MatMulSchedule)>,
    ordinary_four_warp_regions: HashMap<usize, (MatMulSchedule, MatMulSchedule)>,
    square128_streamed_nodes: HashSet<NodeIndex>,
    square128_streamed_regions: HashSet<usize>,
}

impl PtxExecutionPlan {
    #[cfg(test)]
    pub(crate) fn build<D: crate::tile::TileDType, G>(graph: &TensorGraph<D, G>) -> Result<Self> {
        Self::build_with_reduction_mode(graph, PtxReductionMode::Strict)
    }

    pub(crate) fn build_with_reduction_mode<D: crate::tile::TileDType, G>(
        graph: &TensorGraph<D, G>,
        reduction_mode: PtxReductionMode,
    ) -> Result<Self> {
        Ok(Self {
            plan: ExecutionPlan::build_for(graph, reduction_mode, &PtxDispatch)?,
            ..Self::default()
        })
    }

    /// Inspect the same plan through the shared compiler API.
    pub fn as_plan(&self) -> &ExecutionPlan {
        &self.plan
    }
    pub fn steps(&self) -> &[PtxPlanStep] {
        self.plan.steps()
    }
    pub fn regions(&self) -> &[FusionRegion] {
        self.plan.regions()
    }
    pub fn matmul_regions(&self) -> &[MatMulRegion] {
        self.plan.matmul_regions()
    }
    pub fn reduction_regions(&self) -> &[ReductionRegion] {
        self.plan.reduction_regions()
    }
    pub fn matmul_schedules(&self) -> &HashMap<NodeIndex, MatMulSchedule> {
        self.plan.matmul_schedules()
    }
    pub fn online_regions(&self) -> &[OnlineRegion] {
        self.plan.online_regions()
    }
    pub fn fusion_decisions(&self) -> &[FusionDecision] {
        self.plan.fusion_decisions()
    }
    pub fn describe_fusion(&self) -> String {
        self.plan.describe_fusion()
    }
    pub fn graph_output(&self) -> Option<NodeIndex> {
        self.plan.graph_output()
    }

    pub fn virtual_value(&self, node: NodeIndex) -> Option<&VirtualTensor> {
        self.plan.virtual_value(node)
    }
    pub fn value_shape(&self, node: NodeIndex) -> Option<&Shape> {
        self.plan.value_shape(node)
    }
    pub fn kernel_features<D: TileDType, G>(
        &self,
        graph: &TensorGraph<D, G>,
    ) -> Vec<FusionFeatures> {
        self.plan.kernel_features(graph)
    }
    pub fn kernel_features_for_execution<D: TileDType, G>(
        &self,
        graph: &TensorGraph<D, G>,
        flavor: PtxExecutionFlavor,
    ) -> Vec<FusionFeatures> {
        self.plan.kernel_features_for_execution(graph, flavor)
    }
    pub fn set_online_weight_sharing(&mut self, enabled: bool) {
        self.plan.set_online_weight_sharing(enabled)
    }
    pub fn set_serial_reduction_block_threads(&mut self, threads: u32) -> Result<()> {
        self.plan.set_serial_reduction_block_threads(threads)
    }
    pub fn select_fusion<D: TileDType, G>(
        &mut self,
        graph: &TensorGraph<D, G>,
        scorer: &dyn FusionScorer,
    ) -> Result<()> {
        self.select_fusion_with_serial_threads(graph, scorer, None)
    }
    pub(crate) fn select_fusion_with_serial_threads<D: TileDType, G>(
        &mut self,
        graph: &TensorGraph<D, G>,
        scorer: &dyn FusionScorer,
        threads: Option<u32>,
    ) -> Result<()> {
        self.plan
            .select_fusion_with_serial_threads(graph, scorer, threads)
    }
    pub(crate) fn fuse_online<D: TileDType, G>(&mut self, graph: &TensorGraph<D, G>) -> Result<()> {
        self.plan.fuse_online(graph)
    }

    /// Select only proven row-major Block128 regions after graph refinement.
    pub(crate) fn set_column_reduction_policy(
        &mut self,
        policy: crate::tile::ColumnReductionPolicy,
        shared_bytes: usize,
    ) {
        let active: HashSet<_> = self
            .steps()
            .iter()
            .filter_map(|step| match step.action {
                PtxPlanAction::ReductionRegion(id) => Some(id),
                _ => None,
            })
            .collect();

        let limits = crate::tile::ColumnReductionLimits {
            max_threads_per_block: 1024,
            shared_bytes_per_block: shared_bytes,
            max_grid_x: i32::MAX as u32,
        };
        for id in 0..self.reduction_regions().len() {
            let selected = active.contains(&id)
                && policy
                    .select(&self.reduction_regions()[id], limits)
                    .is_some();
            if let Some(slot) = self.plan.column_policy_mut(id) {
                *slot = if selected {
                    policy
                } else {
                    crate::tile::ColumnReductionPolicy::Off
                };
            }
        }
    }

    pub(crate) fn retain_column_reductions(
        &mut self,
        mut keep: impl FnMut(usize, &ReductionRegion) -> Result<bool>,
    ) -> Result<()> {
        for id in 0..self.reduction_regions().len() {
            let region = &self.reduction_regions()[id];
            if region.column_tile().is_some() && !keep(id, region)? {
                *self
                    .plan
                    .column_policy_mut(id)
                    .context("missing column policy")? = crate::tile::ColumnReductionPolicy::Off;
            }
        }
        Ok(())
    }

    /// Actual selected column regions, after compiled resource fallback.
    pub fn column_reduction_counts(&self) -> (usize, usize) {
        let mut counts = (0, 0);
        for region in self.reduction_regions() {
            if region.column_tile().is_none() {
                continue;
            }
            match region.column_policy {
                crate::tile::ColumnReductionPolicy::Off => {}
                crate::tile::ColumnReductionPolicy::Four => counts.0 += 1,
                crate::tile::ColumnReductionPolicy::Eight => counts.1 += 1,
            }
        }
        counts
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn schedule_matmuls(
        &mut self,
        capabilities: MatMulCapabilities,
        precision: MatMulPrecision,
        resources: MatMulResources,
        shared_layout: MatMulSharedLayout,
        pipeline: MatMulPipeline,
        supports_async: bool,
        experimental_register_tiles: bool,
    ) -> Result<()> {
        self.schedule_matmuls_with_medium_policy(
            capabilities,
            precision,
            resources,
            shared_layout,
            pipeline,
            supports_async,
            experimental_register_tiles,
            crate::tile::MediumBf16TilePolicy::Off,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn schedule_matmuls_with_medium_policy(
        &mut self,
        capabilities: MatMulCapabilities,
        precision: MatMulPrecision,
        resources: MatMulResources,
        shared_layout: MatMulSharedLayout,
        pipeline: MatMulPipeline,
        supports_async: bool,
        experimental_register_tiles: bool,
        medium_policy: crate::tile::MediumBf16TilePolicy,
    ) -> Result<()> {
        self.schedule_matmuls_with_tile_policies(
            capabilities,
            precision,
            resources,
            shared_layout,
            pipeline,
            supports_async,
            experimental_register_tiles,
            medium_policy,
            crate::tile::LargeBf16TilePolicy::Off,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn schedule_matmuls_with_tile_policies(
        &mut self,
        capabilities: MatMulCapabilities,
        precision: MatMulPrecision,
        resources: MatMulResources,
        shared_layout: MatMulSharedLayout,
        pipeline: MatMulPipeline,
        supports_async: bool,
        experimental_register_tiles: bool,
        medium_policy: crate::tile::MediumBf16TilePolicy,
        large_policy: crate::tile::LargeBf16TilePolicy,
        shared_memory_reuse: bool,
    ) -> Result<()> {
        self.large_matmul_nodes.clear();
        self.large_matmul_regions.clear();
        self.medium_matmul_nodes.clear();
        self.medium_matmul_regions.clear();
        let shapes: HashMap<_, _> = self
            .matmul_schedules()
            .keys()
            .filter_map(|&n| self.value_shape(n).cloned().map(|s| (n, s)))
            .collect();
        for (node, schedule) in self.plan.standalone_schedules_mut() {
            let shape = schedule.logical_shape;
            *schedule = MatMulSchedule::select_with_resources(
                shape.m,
                shape.n,
                shape.k,
                schedule.storage_dtype,
                capabilities,
                precision,
                resources,
            );
            if experimental_register_tiles {
                *schedule = schedule.with_experimental_register_tile(resources);
            }
            let ordinary = *schedule;
            let candidate = medium_policy.select(
                *schedule,
                shapes.get(&node).map_or(&[], Vec::as_slice),
                resources,
            );
            if candidate != *schedule {
                self.medium_matmul_nodes
                    .insert(node, candidate.block_tile.n);
            }
            *schedule = candidate
                .with_shared_layout(shared_layout, resources)?
                .with_pipeline(pipeline, supports_async, true, resources);
            for alternative in large_policy.candidates(
                ordinary,
                shapes.get(&node).map_or(&[], Vec::as_slice),
                shared_memory_reuse,
            ) {
                let Ok(configured) = alternative.with_shared_layout(shared_layout, resources)
                else {
                    continue;
                };
                let configured =
                    configured.with_pipeline(pipeline, supports_async, true, resources);
                if crate::tile::LargeBf16TilePolicy::configured_candidate_fits(
                    configured, resources,
                ) {
                    self.large_matmul_nodes
                        .insert(node, configured.block_tile.m);
                    *schedule = configured;
                    break;
                }
            }
        }

        for index in 0..self.plan.matmul_regions().len() {
            let region = &self.plan.matmul_regions()[index];
            let mut schedule = MatMulSchedule::select_with_resources(
                region.m,
                region.n,
                region.k,
                region.inputs[0].tensor.dtype,
                capabilities,
                precision,
                resources,
            );
            if experimental_register_tiles {
                schedule = schedule.with_experimental_register_tile(resources);
            }
            let ordinary = schedule;
            let candidate = medium_policy.select(schedule, &region.output_shape, resources);
            if candidate != schedule {
                self.medium_matmul_regions
                    .insert(index, candidate.block_tile.n);
            }

            let mut selected = region.pipeline_schedule(
                candidate,
                shared_layout,
                pipeline,
                supports_async,
                resources,
            )?;
            for alternative in
                large_policy.candidates(ordinary, &region.output_shape, shared_memory_reuse)
            {
                let Ok(configured) = region.pipeline_schedule(
                    alternative,
                    shared_layout,
                    pipeline,
                    supports_async,
                    resources,
                ) else {
                    continue;
                };
                if crate::tile::LargeBf16TilePolicy::configured_candidate_fits(
                    configured, resources,
                ) {
                    self.large_matmul_regions
                        .insert(index, configured.block_tile.m);
                    selected = configured;
                    break;
                }
            }
            *self
                .plan
                .region_schedule_mut(index)
                .context("missing matrix region schedule")? = selected;
        }
        Ok(())
    }

    /// A late isolated probe: fusion and all other selected policies remain
    /// baseline. The caller retains this complete plan for JIT fallback.
    pub(crate) fn configure_square128_streamed(
        &mut self,
        shared: MatMulSharedLayout,
        pipeline: MatMulPipeline,
        supports_async: bool,
        resources: MatMulResources,
    ) {
        use crate::tile::large_tile_policy::square128_streamed;
        self.square128_streamed_nodes.clear();
        self.square128_streamed_regions.clear();
        let nodes: Vec<_> = self
            .matmul_schedules()
            .iter()
            .filter_map(|(&node, &base)| {
                if self.medium_matmul_nodes.contains_key(&node)
                    || self.large_matmul_nodes.contains_key(&node)
                {
                    return None;
                }
                let step = self
                    .steps()
                    .iter()
                    .find(|s| s.node == node && s.action == PtxPlanAction::Kernel)?;
                if step.inputs.len() != 2
                    || (
                        base.operand_layouts.0.column_major,
                        base.operand_layouts.1.column_major,
                    ) != (false, false)
                {
                    return None;
                }
                let shape = base.logical_shape;
                for (&input, expected) in step
                    .inputs
                    .iter()
                    .zip([[shape.m, shape.k], [shape.k, shape.n]])
                {
                    let (producer, output) = self.plan.producer(input)?;
                    if producer.action == PtxPlanAction::VirtualView
                        || !producer.virtual_outputs.is_empty()
                        || producer.output_shapes.get(output)?.as_slice() != expected
                    {
                        return None;
                    }
                }
                let selected = square128_streamed::geometry(base, &step.shape, resources)?
                    .with_shared_layout(shared, resources)
                    .ok()?
                    .with_pipeline(pipeline, supports_async, true, resources);
                square128_streamed::configured_fits(selected, resources).then_some((node, selected))
            })
            .collect();
        for (node, selected) in nodes {
            let Some(schedule) = self.plan.standalone_schedule_mut(node) else {
                continue;
            };
            *schedule = selected;
            self.square128_streamed_nodes.insert(node);
        }
        for id in 0..self.matmul_regions().len() {
            let region = &self.matmul_regions()[id];
            if self.medium_matmul_regions.contains_key(&id)
                || self.large_matmul_regions.contains_key(&id)
                || self.batched_attention_matmul_regions.contains_key(&id)
                || !self
                    .steps()
                    .iter()
                    .any(|s| s.action == PtxPlanAction::MatMulRegion(id))
            {
                continue;
            }
            if let Some(selected) = square128_streamed::region_candidate(
                region,
                shared,
                pipeline,
                supports_async,
                resources,
            ) {
                let Some(schedule) = self.plan.region_schedule_mut(id) else {
                    continue;
                };
                *schedule = selected;
                self.square128_streamed_regions.insert(id);
            }
        }
    }
    pub(crate) fn square128_streamed_steps(&self) -> Vec<&PtxPlanStep> {
        self.steps()
            .iter()
            .filter(|step| match step.action {
                PtxPlanAction::Kernel => self.square128_streamed_nodes.contains(&step.node),
                PtxPlanAction::MatMulRegion(id) => self.square128_streamed_regions.contains(&id),
                _ => false,
            })
            .collect()
    }
    pub(crate) fn large_square128_streamed_count(&self) -> usize {
        self.square128_streamed_steps().len()
    }

    /// Region-only, after final fusion/view resolution and ordinary scheduling.
    /// Probe on a clone: every rejection retains the complete configured baseline.
    pub(crate) fn configure_batched_attention_tiles(
        &mut self,
        policy: crate::tile::BatchedAttentionBf16TilePolicy,
        shared: MatMulSharedLayout,
        pipeline: MatMulPipeline,
        supports_async: bool,
        resources: MatMulResources,
        shared_memory_reuse: bool,
    ) {
        self.batched_attention_matmul_regions.clear();
        for id in 0..self.matmul_regions().len() {
            let region = &self.matmul_regions()[id];
            let Some(candidate) = policy.candidate(region, resources, shared_memory_reuse) else {
                continue;
            };
            let Some(configured) =
                candidate.configure(region, shared, pipeline, supports_async, resources)
            else {
                continue;
            };
            // No subsequent generic Auto pass may reset this explicit two-stage
            // choice. Later geometry-specific hooks must leave it unchanged.
            let Some(schedule) = self.plan.region_schedule_mut(id) else {
                continue;
            };
            *schedule = configured;
            self.batched_attention_matmul_regions
                .insert(id, (candidate.role, configured));
        }
    }

    /// Count final schedules, not requests or raw geometry candidates. Grid-M
    /// grouping is an independent traversal choice and may be applied afterward.
    pub fn batched_attention_bf16_tile_counts(&self) -> crate::tile::BatchedAttentionTileCounts {
        let mut counts = crate::tile::BatchedAttentionTileCounts::default();
        for (&id, &(role, expected)) in &self.batched_attention_matmul_regions {
            let Some(region) = self.matmul_regions().get(id) else {
                continue;
            };
            let mut actual = region.schedule;
            actual.grid_group_m = expected.grid_group_m;
            if actual != expected {
                continue;
            }
            match role {
                crate::tile::AttentionTileRole::Scores => counts.scores += 1,
                crate::tile::AttentionTileRole::QueryWidth => counts.query_width += 1,
                crate::tile::AttentionTileRole::WidthQuery => counts.width_query += 1,
            }
            if actual.block_tile.m == 128 {
                counts.tall += 1;
            } else {
                counts.wide += 1;
            }
        }
        counts
    }

    /// Selected ordinary rectangles, checked against the final configured
    /// dimensions/pipeline/reuse rather than requested policy flags.
    pub fn large_bf16_tile_counts(&self) -> (usize, usize) {
        let mut counts = (0, 0);
        let schedules =
            self.large_matmul_nodes
                .iter()
                .filter_map(|(node, &m)| self.matmul_schedules().get(node).map(|s| (s, m)))
                .chain(self.large_matmul_regions.iter().filter_map(|(&id, &m)| {
                    self.matmul_regions().get(id).map(|r| (&r.schedule, m))
                }));
        for (schedule, m) in schedules {
            if schedule.block_tile.m == m
                && schedule.block_tile.k == 32
                && schedule.block_tile.n == if m == 128 { 64 } else { 128 }
                && schedule.plan == crate::tile::MatMulPlan::TensorCoreBF16
                && schedule.storage_dtype == crate::tile::DType::BF16
                && schedule.operand_dtype == crate::tile::DType::BF16
                && schedule.block_threads == (32, 8, 1)
                && schedule.warp_fragments == (2, 2)
                && schedule.warp_topology
                    == (schedule.block_tile.m / 32, schedule.block_tile.n / 32)
                && schedule.pipeline_stages == 2
                && schedule.reuse_shared_memory
                && schedule.async_operands != (false, false)
            {
                if m == 128 {
                    counts.0 += 1;
                } else {
                    counts.1 += 1;
                }
            }
        }
        counts
    }

    /// Last ordinary MatMul hook, after all geometry/pipeline/reuse policies.
    /// Preserve the entire baseline on any proof failure. Regenerating TileIR
    /// after this is mandatory: changing only CUDA's launch block is incorrect.
    pub(crate) fn configure_ordinary_bf16_four_warp_block(
        &mut self,
        enabled: bool,
        resources: MatMulResources,
    ) {
        // Also make a repeated off/on plan-level application transactional.
        for (node, (baseline, selected)) in std::mem::take(&mut self.ordinary_four_warp_nodes) {
            if let Some(actual) = self.plan.standalone_schedule_mut(node) {
                restore_ordinary_block(actual, baseline, selected);
            }
        }
        for (id, (baseline, selected)) in std::mem::take(&mut self.ordinary_four_warp_regions) {
            if let Some(region) = self.plan.region_schedule_mut(id) {
                restore_ordinary_block(region, baseline, selected);
            }
        }
        if !enabled {
            return;
        }
        // A bare MatMul has canonical materialized matrices. Virtual producers
        // are rejected here; their composed maps belong to the region proof.
        let nodes: Vec<_> = self
            .matmul_schedules()
            .iter()
            .filter_map(|(&node, &baseline)| {
                if self.medium_matmul_nodes.contains_key(&node)
                    || self.large_matmul_nodes.contains_key(&node)
                {
                    return None;
                }
                let step = self
                    .steps()
                    .iter()
                    .find(|step| step.node == node && step.action == PtxPlanAction::Kernel)?;
                let shape = baseline.logical_shape;
                if step.inputs.len() != 2
                    || (
                        baseline.operand_layouts.0.column_major,
                        baseline.operand_layouts.1.column_major,
                    ) != (false, false)
                {
                    return None;
                }
                for (&input, expected) in step
                    .inputs
                    .iter()
                    .zip([[shape.m, shape.k], [shape.k, shape.n]])
                {
                    let (producer, output) = self.plan.producer(input)?;
                    if producer.action == PtxPlanAction::VirtualView
                        || !producer.virtual_outputs.is_empty()
                        || producer.output_shapes.get(output)?.as_slice() != expected
                    {
                        return None;
                    }
                }
                let selected =
                    crate::tile::ordinary_bf16_block::candidate(baseline, &step.shape, resources)?;
                Some((node, baseline, selected))
            })
            .collect();
        for (node, baseline, selected) in nodes {
            let Some(schedule) = self.plan.standalone_schedule_mut(node) else {
                continue;
            };
            *schedule = selected;
            self.ordinary_four_warp_nodes
                .insert(node, (baseline, selected));
        }
        let regions: Vec<_> = self
            .matmul_regions()
            .iter()
            .enumerate()
            .filter_map(|(id, region)| {
                if self.medium_matmul_regions.contains_key(&id)
                    || self.large_matmul_regions.contains_key(&id)
                    || self.batched_attention_matmul_regions.contains_key(&id)
                    || !self
                        .steps()
                        .iter()
                        .any(|step| step.action == PtxPlanAction::MatMulRegion(id))
                {
                    return None;
                }
                let selected =
                    crate::tile::ordinary_bf16_block::region_candidate(region, resources)?;
                Some((id, region.schedule, selected))
            })
            .collect();
        for (id, baseline, selected) in regions {
            let Some(schedule) = self.plan.region_schedule_mut(id) else {
                continue;
            };
            *schedule = selected;
            self.ordinary_four_warp_regions
                .insert(id, (baseline, selected));
        }
    }

    /// Actual selected ordinary 128-thread kernels, not requests. Independent
    /// grid traversal changes do not affect ownership or candidate identity.
    pub fn ordinary_bf16_four_warp_count(&self) -> usize {
        let mut count = 0;
        for (&node, &(_, selected)) in &self.ordinary_four_warp_nodes {
            if self
                .matmul_schedules()
                .get(&node)
                .is_some_and(|actual| same_ordinary_block(*actual, selected))
            {
                count += 1;
            }
        }
        for (&id, &(_, selected)) in &self.ordinary_four_warp_regions {
            if self
                .matmul_regions()
                .get(id)
                .is_some_and(|region| same_ordinary_block(region.schedule, selected))
            {
                count += 1;
            }
        }
        count
    }

    /// Actual selected medium square/tall matrices, verified after layout,
    /// pipeline and later resource-preserving schedule hooks.
    pub fn medium_bf16_tile_counts(&self) -> (usize, usize) {
        let schedules = self
            .medium_matmul_nodes
            .iter()
            .filter_map(|(n, &width)| self.matmul_schedules().get(n).map(|s| (s, width)))
            .chain(
                self.medium_matmul_regions
                    .iter()
                    .filter_map(|(&i, &width)| {
                        self.matmul_regions().get(i).map(|r| (&r.schedule, width))
                    }),
            );
        let mut counts = (0, 0);
        for (s, width) in schedules {
            if s.plan == crate::tile::MatMulPlan::TensorCoreBF16
                && s.block_tile.m == 64
                && s.block_tile.n == width
                && s.block_tile.k == 32
                && s.block_threads == (32, 8, 1)
                && s.warp_topology == (2, 2)
                && s.warp_fragments == (if width == 64 { (2, 2) } else { (2, 1) })
            {
                if width == 64 {
                    counts.0 += 1;
                } else if width == 32 {
                    counts.1 += 1;
                }
            }
        }
        counts
    }

    /// Reorder output tiles without changing matmul arithmetic or launch dimensions.
    pub fn set_matmul_grid_group_m(&mut self, group: usize) -> Result<()> {
        MatMulSchedule::validate_grid_group_m(group)?;
        for schedule in self.plan.matrix_schedules_mut() {
            schedule.grid_group_m = group;
        }
        Ok(())
    }
    /// Repartition only already-selected large BF16 tiles after pipeline selection.
    pub fn set_bf16_eight_compute_warps(&mut self, enabled: bool) {
        if enabled {
            for schedule in self.plan.matrix_schedules_mut() {
                *schedule = schedule.with_experimental_bf16_eight_compute_warps();
            }
        }
    }
    /// Select a bounded synchronous BF16 tile after ordinary scheduling.
    pub fn set_matmul_narrow_bf16_tile(&mut self, enabled: bool, resources: MatMulResources) {
        if enabled {
            for schedule in self.plan.matrix_schedules_mut() {
                *schedule = schedule.with_experimental_narrow_bf16_tile(resources);
            }
        }
    }
    /// Toggle scratch allocation after schedule selection.
    pub fn set_matmul_shared_memory_reuse(&mut self, enabled: bool) {
        for schedule in self.plan.matrix_schedules_mut() {
            *schedule = schedule.with_shared_memory_reuse(enabled);
        }
    }
}
fn same_ordinary_block(mut actual: MatMulSchedule, selected: MatMulSchedule) -> bool {
    actual.grid_group_m = selected.grid_group_m;
    actual == selected
}

fn restore_ordinary_block(
    actual: &mut MatMulSchedule,
    baseline: MatMulSchedule,
    selected: MatMulSchedule,
) {
    if same_ordinary_block(*actual, selected) {
        let group = actual.grid_group_m;
        *actual = baseline;
        actual.grid_group_m = group;
    }
}
