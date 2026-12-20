use crate::graph::{TensorGraph, TensorGraphNode};
use crate::tile::*;

pub fn resources() -> MatMulResources {
    MatMulResources {
        shared_bytes_per_sm: 100 * 1024,
        threads_per_sm: 1536,
        ..MatMulResources::default()
    }
}
pub fn fixture(m: usize, n: usize, k: usize) -> MatMulRegion {
    let mut graph = TensorGraph::<half::bf16>::new();
    let a = graph.graph.add_node(TensorGraphNode::Input {
        name: "a",
        shape: vec![4, m, k],
    });
    let b = graph.graph.add_node(TensorGraphNode::Input {
        name: "b",
        shape: vec![4, k, n],
    });
    let out = graph.graph.add_node(TensorGraphNode::MatMul {
        shape: vec![4, m, n],
    });
    graph.graph.add_edge(a, out, 0);
    graph.graph.add_edge(b, out, 1);
    let mut region = MatMulRegion::from_graph(&graph, out, vec![], vec![out]).unwrap();
    region.schedule = MatMulSchedule::select_with_resources(
        m,
        n,
        k,
        DType::BF16,
        MatMulCapabilities {
            tf32: true,
            f16: true,
            bf16: true,
        },
        MatMulPrecision::NativeHalf,
        resources(),
    );
    region.schedule.block_tile.k = 64;
    let total = 4 * k;
    region.inputs[0].source_shape = vec![total, m];
    region.inputs[0].tensor = VirtualTensor::identity(a, vec![total, m], DType::BF16)
        .permute(&[1, 0])
        .unwrap()
        .reshape(vec![m, 4, k])
        .unwrap()
        .permute(&[1, 0, 2])
        .unwrap();
    region.inputs[1].source_shape = vec![total, n];
    region.inputs[1].tensor = VirtualTensor::identity(b, vec![total, n], DType::BF16)
        .reshape(vec![4, k, n])
        .unwrap();
    // Reproduce the actual old Padded Acol/Brow two-stage family without CUDA.
    region.schedule = region
        .schedule
        .with_operand_orientations(MatMulSharedLayout::Padded, (true, false), resources())
        .unwrap()
        .with_operand_pipeline(MatMulPipeline::Auto, true, true, (true, true), resources());
    region
}

#[cfg(feature = "cuda")]
pub fn rectangle_candidate(
    r: &MatMulRegion,
    budget: MatMulResources,
    asynchronous: bool,
) -> anyhow::Result<(MatMulSchedule, TileIR)> {
    let c = SplitKBf16TilePolicy::Square64
        .candidate(
            r,
            4,
            r.k.checked_mul(4)
                .ok_or_else(|| anyhow::anyhow!("K overflow"))?,
            budget,
            true,
        )
        .ok_or_else(|| anyhow::anyhow!("outside exact current split physical family"))?;
    c.rectangle128x64_partial_ir(r, budget, asynchronous)
}
