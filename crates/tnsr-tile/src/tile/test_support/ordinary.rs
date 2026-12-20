use crate::graph::{TensorGraph, TensorGraphNode};
use crate::tile::*;

pub fn resources() -> MatMulResources {
    MatMulResources {
        shared_bytes_per_sm: 100 * 1024,
        threads_per_sm: 1536,
        ..MatMulResources::default()
    }
}
pub fn schedule(m: usize, n: usize, k: usize, orientations: (bool, bool)) -> MatMulSchedule {
    MatMulSchedule::select_with_resources(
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
    )
    .with_operand_orientations(MatMulSharedLayout::Auto, orientations, resources())
    .unwrap()
    .with_pipeline(MatMulPipeline::Auto, true, true, resources())
    .with_shared_memory_reuse(true)
}
pub fn region(orientations: (bool, bool)) -> MatMulRegion {
    let mut g = TensorGraph::<half::bf16>::new();
    let a = g.graph.add_node(TensorGraphNode::Input {
        name: "a",
        shape: vec![2048, 64],
    });
    let b = g.graph.add_node(TensorGraphNode::Input {
        name: "b",
        shape: vec![64, 256],
    });
    let out = g.graph.add_node(TensorGraphNode::MatMul {
        shape: vec![2048, 256],
    });
    g.graph.add_edge(a, out, 0);
    g.graph.add_edge(b, out, 1);
    let mut r = MatMulRegion::from_graph(&g, out, vec![], vec![out]).unwrap();
    r.schedule = schedule(2048, 256, 64, orientations);
    for (input, transposed) in r.inputs.iter_mut().zip([orientations.0, orientations.1]) {
        if transposed {
            input.source_shape = vec![input.tensor.shape[1], input.tensor.shape[0]];
            input.tensor =
                VirtualTensor::identity(input.node, input.source_shape.clone(), DType::BF16)
                    .permute(&[1, 0])
                    .unwrap();
        }
    }
    r
}
