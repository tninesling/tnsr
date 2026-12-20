//! Bind live gradient views and compile resident kernels on the device.
use super::DeviceValue;
use crate::graph::TensorGraph;
use crate::tile::{TileGraph, TileIR};
use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, CudaModule};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;
#[cfg(test)]
pub(super) use tnsr_cuda_kernels::optimizer::adam_batch;
pub(super) use tnsr_cuda_kernels::optimizer::{
    HEALTH_GROUP_SIZE, accumulate_view, adam, adam_batch_with_decay, adam_bf16_first,
    adam_with_decay,
};

pub(super) struct Kernels {
    pub module: Arc<CudaModule>,
    pub names: Vec<String>,
}
impl Kernels {
    pub fn compile(device: &Arc<CudaContext>, kernels: Vec<TileIR>) -> Result<Self> {
        let count = kernels.len();
        let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
        tiles.region_kernels = kernels
            .into_iter()
            .enumerate()
            .map(|(region_id, ir)| crate::tile::graph::TileRegionKernel { region_id, ir })
            .collect();
        tiles.optimize_indices()?;
        let graph = crate::ptx::PtxGraph::from(tiles)
            .with_target(crate::ptx::PtxTarget::from_context(device)?);
        let names = (0..count)
            .map(|i| {
                graph
                    .region_kernel_name(i)
                    .map(str::to_owned)
                    .context("resident kernel name absent")
            })
            .collect::<Result<Vec<_>>>()?;
        let module = device
            .load_module(Ptx::from_src(graph.to_ptx()))
            .context("compile resident TileIR module")?;
        Ok(Self { module, names })
    }
}

pub(super) fn accumulate(value: &DeviceValue, len: usize, overwrite: bool) -> Result<TileIR> {
    accumulate_view(&value.view, &value.source_shape, len, overwrite)
}
