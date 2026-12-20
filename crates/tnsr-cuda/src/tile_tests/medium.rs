use crate::graph::TensorGraph;
use crate::tile::test_support::medium::*;
use crate::{
    graph::TensorGraphNode,
    ptx::{PtxGraph, PtxTarget},
    tile::{
        DType, MatMulPipeline, MatMulRegion, MatMulSharedLayout, MediumBf16TilePolicy, TileGraph,
    },
};
use anyhow::Result;

#[test]
fn medium_square_and_tall_use_ordinary_layout_pipeline_and_codegen() -> Result<()> {
    for n in [5504, 6144, 4096, 2048] {
        for transpose_b in [false, true] {
            let mut graph = TensorGraph::<half::bf16>::new();
            let a = graph.graph.add_node(TensorGraphNode::Input {
                name: "a",
                shape: vec![128, 2048],
            });
            let b = graph.graph.add_node(TensorGraphNode::Input {
                name: "b",
                shape: vec![2048, n],
            });
            let out = graph.graph.add_node(TensorGraphNode::MatMul {
                shape: vec![128, n],
            });
            graph.graph.add_edge(a, out, 0);
            graph.graph.add_edge(b, out, 1);
            let mut region = MatMulRegion::from_graph(&graph, out, vec![], vec![out])?;
            if transpose_b {
                region.inputs[1].source_shape = vec![n, 2048];
                region.inputs[1].tensor =
                    crate::tile::VirtualTensor::identity(b, vec![n, 2048], DType::BF16)
                        .permute(&[1, 0])?;
            }
            region.schedule = MediumBf16TilePolicy::SquareThenTall.select(
                base(128, n, 2048),
                &[128, n],
                resources(),
            );
            let before = region.schedule;
            assert_eq!(before.pipeline_stages, 1);
            assert_eq!(before.async_operands, (false, false));
            region.configure_pipeline(
                MatMulSharedLayout::Auto,
                MatMulPipeline::Auto,
                true,
                resources(),
            )?;
            assert_eq!(region.schedule.pipeline_stages, 2);
            assert_eq!(region.schedule.copy_bytes, 16);
            assert!(region.schedule.shared_mem_bytes() <= resources().shared_bytes_per_block);
            assert!(resources().shared_bytes_per_sm / region.schedule.shared_mem_bytes() >= 2);
            let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
            tiles.add_matmul_regions(&[region.clone()])?;
            tiles.optimize_indices()?;
            for ir in tiles.graph.node_weights() {
                ir.validate_layouts()?;
            }
            let source = PtxGraph::from(tiles)
                .with_target(PtxTarget::sm80())
                .module_source();
            let square = n != 2048;
            assert_eq!(
                source.matches("wmma.mma").count(),
                if square { 8 } else { 4 }
            );
            assert!(source.contains("cp.async"));
            assert!(source.contains(&format!(
                ".shared .align 32 .b8 shared[{}];",
                region.schedule.shared_mem_bytes()
            )));
        }
    }
    Ok(())
}
