use crate::graph::{TensorGraph, TensorGraphNode};
use crate::tile::*;

pub fn resources() -> MatMulResources {
    MatMulResources {
        shared_bytes_per_block: 48 * 1024,
        shared_bytes_per_sm: 100 * 1024,
        registers_per_sm: 64 * 1024,
        threads_per_sm: 1536,
    }
}
pub fn fixture(batch: usize, heads: usize, m: usize, n: usize, k: usize) -> MatMulRegion {
    let mut graph = TensorGraph::<half::bf16>::new();
    let a = graph.graph.add_node(TensorGraphNode::Input {
        name: "a",
        shape: vec![batch, heads, m, k],
    });
    let b = graph.graph.add_node(TensorGraphNode::Input {
        name: "b",
        shape: vec![batch, heads, k, n],
    });
    let output = graph.graph.add_node(TensorGraphNode::MatMul {
        shape: vec![batch, heads, m, n],
    });
    graph.graph.add_edge(a, output, 0);
    graph.graph.add_edge(b, output, 1);
    let mut region = MatMulRegion::from_graph(&graph, output, vec![], vec![output]).unwrap();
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
    region
}
pub fn model_views(region: &mut MatMulRegion) {
    let (batch, heads) = (region.batch_shape[0], region.batch_shape[1]);
    for input in &mut region.inputs {
        let matrix = &input.tensor.shape[2..];
        let axes = match matrix {
            [512, 64] => [0, 2, 1, 3],
            [64, 512] => [0, 2, 3, 1],
            _ => continue,
        };
        input.source_shape = vec![batch * 512, heads * 64];
        input.tensor = VirtualTensor::identity(input.node, input.source_shape.clone(), DType::BF16)
            .reshape(vec![batch, 512, heads, 64])
            .unwrap()
            .permute(&axes)
            .unwrap();
    }
}
