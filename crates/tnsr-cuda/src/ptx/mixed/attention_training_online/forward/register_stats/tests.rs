use super::*;
use crate::tile::{TileGraph, TileIR};
use anyhow::Result;
use tnsr_cuda_kernels::attention::{ReadLayout, Shape, Transport};
#[path = "gpu.rs"]
mod gpu;
use crate::{
    graph::TensorGraph,
    ptx::{PtxGraph, PtxTarget},
};
fn source(ir: TileIR) -> Result<String> {
    let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
    tiles
        .region_kernels
        .push(crate::tile::graph::TileRegionKernel { region_id: 0, ir });
    tiles.optimize_indices()?;
    Ok(PtxGraph::from(tiles)
        .with_target(PtxTarget::sm80())
        .to_ptx())
}
#[test]
fn online_register_stats_global_entry_keeps_exact_default_ir_and_ptx() -> Result<()> {
    for shape in [Shape::new(8, 8)?, Shape::new(32, 8)?] {
        for layout in [ReadLayout::HeadMajor, ReadLayout::SequenceMajor] {
            for transport in [Transport::Scalar, Transport::Async16] {
                let old = ir_with_transport(shape, layout, transport)?;
                let explicit =
                    ir_with_statistics(shape, layout, transport, StatisticsStorage::Global)?;
                assert_eq!(format!("{old:?}"), format!("{explicit:?}"));
                assert_eq!(source(old)?, source(explicit)?);
            }
        }
    }
    Ok(())
}
