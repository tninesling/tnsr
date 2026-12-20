//! Lower the selected physical steps to Tile IR before backend code generation.
use crate::{
    ExecutionPlan, PlanAction,
    graph::{NodeIndex, TensorGraph},
    tile::{DType, TileDType, TileGraph},
};
use anyhow::Result;
use std::collections::HashMap;

impl ExecutionPlan {
    /// Lower the original graph using this plan's schedules and homogeneous storage.
    /// The graph must be the same graph used to build the plan.
    pub fn lower<D: TileDType, G>(&self, graph: &TensorGraph<D, G>) -> Result<TileGraph> {
        self.lower_with_storage(graph, false, &HashMap::new())
    }

    /// Carry per-value storage choices across virtual views and attach them to
    /// physical kernel parameters. Explicit schedules take precedence over the
    /// fallback TF32 capability. The backend can optimize indices after applying
    /// its final scheduling passes.
    pub fn lower_with_storage<D: TileDType, G>(
        &self,
        graph: &TensorGraph<D, G>,
        supports_tf32: bool,
        storage: &HashMap<NodeIndex, DType>,
    ) -> Result<TileGraph> {
        let mut tile_graph =
            TileGraph::from_with_matmul_schedules(graph, supports_tf32, self.matmul_schedules());
        tile_graph.add_fusion_regions(self.regions())?;
        tile_graph.add_reduction_regions(self.reduction_regions())?;
        tile_graph.add_matmul_regions(self.matmul_regions())?;
        // Only emit kernels selected by the final plan; fused-away regions retain
        // diagnostic metadata but must not bloat the loaded module.
        tile_graph.region_kernels.retain(|k| {
            self.steps()
                .iter()
                .any(|s| s.action == PlanAction::PointwiseRegion(k.region_id))
        });
        tile_graph.reduction_region_kernels.retain(|k| {
            self.steps()
                .iter()
                .any(|s| s.action == PlanAction::ReductionRegion(k.region_id))
        });
        tile_graph.matmul_region_kernels.retain(|k| {
            self.steps()
                .iter()
                .any(|s| s.action == PlanAction::MatMulRegion(k.region_id))
        });
        for (id, region) in self.online_regions().iter().enumerate() {
            tile_graph
                .region_kernels
                .push(crate::tile::graph::TileRegionKernel {
                    region_id: self.regions().len() + id,
                    ir: region.lower_to_tile_ir(id)?,
                });
        }
        for step in self.steps() {
            if let Some(view) = &step.materialized_view {
                tile_graph.set_materialized_view(step.node, view, graph[view.source].shape())?;
            }
        }
        tile_graph.set_physical_nodes(
            self.steps()
                .iter()
                .filter_map(|step| (step.action == PlanAction::Kernel).then_some(step.node))
                .collect(),
        );
        if !storage.is_empty() {
            let mut dtypes = storage.clone();
            for step in self.steps() {
                if step.action == PlanAction::VirtualView {
                    for (&output, view) in step.outputs.iter().zip(&step.virtual_outputs) {
                        if let Some(&dtype) = dtypes.get(&view.source) {
                            dtypes.insert(output, dtype);
                        }
                    }
                    continue;
                }
                let ir = match step.action {
                    PlanAction::Kernel => tile_graph.graph.node_weight_mut(step.node),
                    PlanAction::PointwiseRegion(id) => tile_graph
                        .region_kernels
                        .iter_mut()
                        .find(|k| k.region_id == id)
                        .map(|k| &mut k.ir),
                    PlanAction::ReductionRegion(id) => tile_graph
                        .reduction_region_kernels
                        .iter_mut()
                        .find(|k| k.region_id == id)
                        .map(|k| &mut k.ir),
                    PlanAction::MatMulRegion(id) => tile_graph
                        .matmul_region_kernels
                        .iter_mut()
                        .find(|k| k.region_id == id)
                        .map(|k| &mut k.ir),
                    _ => None,
                };
                if let Some(ir) = ir {
                    for (param, node) in ir
                        .params
                        .iter_mut()
                        .zip(step.inputs.iter().chain(&step.outputs))
                    {
                        if let Some(&dtype) = dtypes.get(node) {
                            param.dtype = dtype;
                        }
                    }
                }
            }
        }

        Ok(tile_graph)
    }
}
