use super::{Binding, program::Kernel};
use crate::{
    graph::TensorGraph,
    ptx::{PtxGraph, PtxTarget},
    tile::TileGraph,
};
use anyhow::{Context, Result, ensure};
use cudarc::{
    driver::{CudaStream, LaunchConfig},
    nvrtc::Ptx,
};
use std::sync::Arc;

pub(crate) fn convert(
    stream: &Arc<CudaStream>,
    source: Binding,
    target: Binding,
    accumulate: bool,
) -> Result<Kernel> {
    ensure!(
        source.len == target.len,
        "linear conversion extent mismatch"
    );
    let len = source.len;
    let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
    tiles.region_kernels = vec![crate::tile::graph::TileRegionKernel {
        region_id: 0,
        ir: tnsr_cuda_kernels::linear::convert(source.dtype, target.dtype, len, accumulate)?,
    }];
    tiles.optimize_indices()?;
    let graph = PtxGraph::from(tiles).with_target(PtxTarget::from_context(stream.context())?);
    let name = graph
        .region_kernel_name(0)
        .context("linear cast kernel absent")?;
    let module = stream
        .context()
        .load_module(Ptx::from_src(graph.to_ptx()))?;
    Ok(Kernel {
        owner: None,
        label: format!("convert {:?} to {:?} len={len}", source.dtype, target.dtype),
        function: module.load_function(name)?,
        config: LaunchConfig::for_num_elems(u32::try_from(len)?),
        pointers: vec![source.pointer, target.pointer],
        zero_before: None,
    })
}
