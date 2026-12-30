use super::*;
use crate::ptx::{PtxGraph, PtxTarget};
use crate::tile::{TileGraph, graph::TileRegionKernel};

pub(super) fn mask(s: usize, window: usize, corrupt: bool) -> Result<TensorExpr<f32>> {
    let causal = RotaryDecoder::causal_mask(s)?;
    let q = TensorExpr::constant((0..s).map(|x| x as f32).collect(), vec![1, 1, s, 1]);
    let mut offsets: Vec<_> = (0..s).map(|x| (x + window - 1) as f32).collect();
    if corrupt {
        offsets[s - 1] += 1.;
    }
    let last = TensorExpr::constant(offsets, vec![1, 1, 1, s]);
    Ok(causal + TensorExpr::constant(vec![f32::NEG_INFINITY], vec![]).mask(q.gt(last)))
}

#[test]
fn window_plan_requires_exact_symbolic_band_and_suppresses_squares() -> Result<()> {
    let s = 192;
    for corrupt in [false, true] {
        let params = [0, 1, 2, 3].map(|_| Parameter::new(vec![0.; 2 * s * 64], vec![1, 2, s, 64]));
        let [q, k, v, dy] = params
            .each_ref()
            .map(|p| TensorExpr::from(p.clone()).cast(ValueDType::BF16));
        let scores = q.matmul(k.transpose()).cast(ValueDType::F32) * 0.125 + mask(s, 67, corrupt)?;
        let o = softmax(scores, 3)
            .cast(ValueDType::BF16)
            .matmul(v)
            .cast(ValueDType::F32);
        let loss = (o.clone() * dy.cast(ValueDType::F32) + o.clone() * o * 0.)
            .reshape(vec![2 * s * 64])
            .reduce_sum(0);
        let mut graph = TensorGraph::new();
        let out = graph.add_expr(&loss, false);
        let graph = graph.with_gradients_with_options(
            out,
            GradientOptions {
                compact_softmax: true,
            },
        );
        let plan = Plan::new(&graph, 1, &mut HashMap::new());
        if corrupt {
            assert!(plan.is_err());
            continue;
        }
        let plan = plan?;
        assert_eq!(plan.pairs[0].window, 67);
        for n in graph.graph.node_indices() {
            if graph[n].shape().ends_with(&[s, s]) {
                assert!(plan.skip.contains(&n), "square escaped at {n:?}");
            }
        }
    }
    Ok(())
}

#[test]
fn window_kernels_produce_ptx_without_device() -> Result<()> {
    let layout = ReadLayout::HeadMajor;
    for (s, window) in [
        (1024, 1),
        (1024, 67),
        (1024, 512),
        (12_288, 512),
        (16_384, 16_384),
    ] {
        let shape = Shape {
            window,
            ..Shape::tiled(1, 16, s)?
        };
        for ir in [
            forward::ir(shape, layout)?,
            backward::d_query_ir(shape, layout, layout)?,
            backward::d_key_value_ir(shape, layout, layout)?,
        ] {
            ir.validate_layouts()?;
            let mut graph = TileGraph::from_graph(&TensorGraph::<f32>::new());
            graph
                .region_kernels
                .push(TileRegionKernel { region_id: 0, ir });
            graph.optimize_indices()?;
            let source = PtxGraph::from(graph)
                .with_target(PtxTarget::sm80())
                .to_ptx();
            assert!(source.contains("mma.sync"));
        }
    }
    Ok(())
}
