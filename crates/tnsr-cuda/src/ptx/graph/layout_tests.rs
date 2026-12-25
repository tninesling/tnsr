use super::*;
use crate::graph::TensorGraph;
use crate::tensor::TensorExpr;

type Case = (TensorExpr<f32>, usize, fn(usize) -> usize);

fn cases() -> [Case; 6] {
    let input = |shape| TensorExpr::<f32>::input("x", shape);
    [
        (
            input(vec![1, 1024, 8, 64]).permute(vec![0, 2, 1, 3]),
            524288,
            |i| ((i / 64 % 1024) * 8 + i / 65536) * 64 + i % 64,
        ),
        (input(vec![1, 1024, 1]).broadcast_axis(2, 512), 1024, |i| {
            i / 512
        }),
        (input(vec![1, 8, 1, 64]).broadcast_axis(2, 1024), 512, |i| {
            i / 65536 * 64 + i % 64
        }),
        (input(vec![2, 1, 3, 5]).broadcast_axis(1, 7), 30, |i| {
            i / 105 * 15 + i % 15
        }),
        (input(vec![2, 3, 5]).permute(vec![2, 0, 1]), 30, |i| {
            i % 6 * 5 + i / 6
        }),
        (input(vec![1, 1]).broadcast_axis(0, 23), 1, |_| 0),
    ]
}

fn compile(expression: TensorExpr<f32>) -> (PtxGraph, NodeIndex) {
    let graph: TensorGraph<f32> = expression.into();
    let output = graph
        .graph
        .node_indices()
        .find(|&node| {
            matches!(
                graph[node],
                crate::graph::TensorGraphNode::Permute { .. }
                    | crate::graph::TensorGraphNode::BroadcastAxis { .. }
            )
        })
        .unwrap();
    let mut tiles = TileGraph::from_graph(&graph);
    tiles.optimize_indices().unwrap();
    (PtxGraph::from(tiles), output)
}

#[test]
fn standalone_layout_indices_use_strength_reduction() {
    for (expression, _, _) in cases().into_iter().take(3) {
        let (ptx, _) = compile(expression);
        let source = ptx.module_source();
        assert!(source.contains("ld.global") && source.contains("st.global"));
        assert!(source.contains("shr.u64"));
        assert!(!source.contains("div.u64"));
    }
}

// Launch the standalone kernel directly to avoid fusion or virtual readback.
#[test]
fn standalone_layout_cuda_matches_source_offsets() -> anyhow::Result<()> {
    use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
    use cudarc::nvrtc::Ptx;
    let device = match CudaContext::new(0) {
        Ok(device) => device,
        Err(_) if std::env::var_os("TNSR_REQUIRE_CUDA").is_none() => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let stream = device.new_stream()?;
    let target = crate::ptx::PtxTarget::from_context(&device)?;
    for (expression, input_len, offset) in cases() {
        let len: usize = expression.shape().iter().product();
        let (ptx, node) = compile(expression);
        let ptx = ptx.with_target(target);
        let module = device.load_module(Ptx::from_src(ptx.module_source()))?;
        let function = module.load_function(ptx.kernel_name(node).unwrap())?;
        let values: Vec<_> = (1..=input_len).map(|i| i as f32).collect();
        let input = stream.memcpy_stod(&values)?;
        let mut output = stream.alloc_zeros::<f32>(len)?;
        let mut launch = stream.launch_builder(&function);
        launch.arg(&input).arg(&mut output);
        // SAFETY: the two f32 buffers match the kernel's ordered parameters,
        // are disjoint and sized for its shapes. The kernel guards tail lanes.
        unsafe {
            launch.launch(LaunchConfig::for_num_elems(u32::try_from(len)?))?;
        }
        for (i, value) in stream.memcpy_dtov(&output)?.into_iter().enumerate() {
            assert_eq!(value.to_bits(), values[offset(i)].to_bits(), "output {i}");
        }
    }
    Ok(())
}

#[test]
fn legacy_layout_statements_match_canonical_loads() -> anyhow::Result<()> {
    for (expr, _, _) in cases() {
        let graph: TensorGraph<f32> = expr.into();
        let mut tiles = TileGraph::from_graph(&graph);
        let expected = PtxGraph::from(tiles.clone()).to_ptx();
        let node = graph.toposort().pop().unwrap();
        let input_shape = graph[graph.inputs(node)[0]].shape().clone();
        let load = tiles.graph[node]
            .body
            .stmts
            .iter_mut()
            .find(|s| matches!(s, Stmt::Load { .. }))
            .unwrap();
        let Stmt::Load { dest, .. } = *load else {
            unreachable!()
        };
        *load = match &graph[node] {
            crate::graph::TensorGraphNode::Permute { axes, shape } => Stmt::Reindex {
                dest,
                src: dest,
                input_shape,
                output_shape: shape.clone(),
                axes: axes.clone(),
            },
            crate::graph::TensorGraphNode::BroadcastAxis { axis, shape } => Stmt::BroadcastAxis {
                dest,
                src: dest,
                input_shape,
                output_shape: shape.clone(),
                axis: *axis,
            },
            _ => unreachable!(),
        };
        assert_eq!(expected, PtxGraph::from(tiles).to_ptx());
    }
    Ok(())
}

#[test]
fn typed_embedding_uses_indexed_scalar_loads() -> anyhow::Result<()> {
    use crate::tensor::IndexTensor;
    for width in [1, 7, 64] {
        let weights = TensorExpr::<f32>::input("w", vec![12, width]);
        for typed in [false, true] {
            let expr = if typed {
                weights
                    .clone()
                    .embedding_indices(IndexTensor::constant(vec![5, 0, 5], vec![3])?)
            } else {
                weights.clone().embedding(TensorExpr::input("ids", vec![3]))
            };
            let graph: TensorGraph<f32> = expr.into();
            let mut tiles = TileGraph::from_graph(&graph);
            tiles.optimize_indices()?;
            let out = graph.toposort().pop().unwrap();
            let body = &tiles.graph[out].body.stmts;
            assert_eq!(
                body.iter().any(|s| matches!(s, Stmt::LoadIndex { .. })),
                typed
            );
            let src = PtxGraph::from(tiles).to_ptx();
            assert_eq!(src.contains("ld.global.u32"), typed);
            assert!(src.contains("st.global.f32"));
        }
    }
    Ok(())
}
