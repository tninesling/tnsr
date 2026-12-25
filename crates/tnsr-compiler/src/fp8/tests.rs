use super::*;
use Role::{Forward, InputGradient, WeightGradient};
use tnsr_core::{
    graph::WithGrad,
    tensor::{Parameter, TensorExpr, ValueDType},
};

fn parameter(rows: usize, cols: usize) -> TensorExpr<f32> {
    Parameter::new(vec![0.1; rows * cols], vec![rows, cols]).into()
}

fn train(y: TensorExpr<f32>) -> TensorGraph<f32, WithGrad> {
    let mut graph = TensorGraph::new();
    let loss = graph.add_expr(&y.mean_all(), false);
    graph.with_gradients(loss)
}

#[test]
fn chooses_logical_formats_on_both_sides_of_each_product() -> Result<()> {
    for dtype in [ValueDType::F32, ValueDType::BF16] {
        let x = parameter(32, 64).cast(dtype);
        let w = parameter(96, 64).cast(dtype).transpose();
        let graph = train(x.matmul(w).cast(ValueDType::F32));
        let selected = plan(&graph)?;
        assert_eq!(selected.len(), 3);
        for (&node, op) in &selected {
            let (m, n, k, lhs, rhs) = match op.role {
                Forward => (32, 96, 64, E4M3, E4M3),
                InputGradient => (32, 64, 96, E5M2, E4M3),
                WeightGradient => (64, 96, 32, E4M3, E5M2),
            };
            assert_eq!((op.m, op.n, op.k, op.lhs, op.rhs), (m, n, k, lhs, rhs));
            assert_eq!(graph[node].shape(), &[m, n]);
            let inputs = graph.inputs(node);
            assert_eq!(graph[inputs[0]].shape(), &[m, k]);
            assert_eq!(graph[inputs[1]].shape(), &[k, n]);
        }
        let forward = graph.without_gradients();
        assert!(forward.matmul_vjps().is_none());
        let selected = plan(&forward)?;
        assert_eq!(selected.len(), 1);
        assert_eq!(selected.values().next().unwrap().role, Forward);
    }
    Ok(())
}

#[test]
fn remaps_pruned_derivatives_and_tracks_checkpoint_recomputation() -> Result<()> {
    let x = TensorExpr::input("x", vec![32, 32]);
    let y = x.matmul(parameter(32, 32)).matmul(parameter(32, 32));
    let graph = train(y);
    let selected = plan(&graph)?;
    assert_eq!(selected.len(), 5);
    let step = graph
        .matmul_vjps()
        .unwrap()
        .iter()
        .find(|v| v.lhs_gradient.is_none())
        .unwrap();
    assert_eq!(selected[&step.rhs_gradient.unwrap()].role, WeightGradient);
    let original = step.forward;
    let (graph, stats) = graph.checkpoint_activations(&[original])?;
    assert_eq!(stats.recomputed_nodes, 1);
    let copy = graph
        .graph
        .node_indices()
        .find(|&n| graph.checkpoint_source(n) == Some(original))
        .unwrap();
    let mut expected = selected;
    expected.insert(copy, expected[&original]);
    assert_eq!(plan(&graph)?, expected);
    Ok(())
}

#[test]
fn excludes_unsupported_shapes_and_atomic_bias_even_when_derivatives_fit() -> Result<()> {
    for (m, n, k) in [(31, 64, 32), (32, 31, 64), (32, 32, 17)] {
        assert!(plan(&train(parameter(m, k).matmul(parameter(k, n))))?.is_empty());
    }
    let batched = TensorExpr::input("x", vec![2, 32, 32]).matmul(parameter(32, 32));
    assert!(plan(&train(batched))?.is_empty());
    let bias: TensorExpr<f32> = Parameter::new(vec![1.; 32], vec![32]).into();
    let linear = parameter(32, 32).linear_bf16(parameter(32, 32), bias)?;
    assert!(plan(&train(linear))?.is_empty());
    let huge: TensorGraph<f32> = TensorExpr::input("x", vec![65536, 32])
        .matmul(TensorExpr::input("w", vec![32, 65536]))
        .into();
    assert!(plan(&huge)?.is_empty());
    Ok(())
}

#[test]
fn excludes_changed_backward_even_when_shapes_are_unchanged() -> Result<()> {
    let mut graph = train(parameter(32, 32).matmul(parameter(32, 32)));
    assert_eq!(plan(&graph)?.len(), 3);
    let da = graph.matmul_vjps().unwrap()[0].lhs_gradient.unwrap();
    let transpose = graph.inputs(da)[1];
    graph.graph[transpose] = Node::Reshape {
        shape: vec![32, 32],
    };
    assert!(plan(&graph)?.is_empty());
    Ok(())
}

#[test]
fn split_k_invalidates_the_entire_training_family() -> Result<()> {
    let mut graph = train(TensorExpr::input("x", vec![2048, 128]).matmul(parameter(128, 128)));
    assert_eq!(plan(&graph)?.len(), 2);
    assert_eq!(graph.split_long_matmul_gradients()?, 1);
    assert!(plan(&graph)?.is_empty());
    Ok(())
}

#[test]
fn planned_graph_executes_forward_and_both_gradients_with_storage_rounding() -> Result<()> {
    use tnsr_core::{
        Executor, SimpleExecutor,
        fp8::{Fp8Config, Fp8Tensor},
    };
    let (m, n, k) = (32, 96, 64);
    let values = |len: usize, step: usize| {
        (0..len)
            .map(|i| ((i * step + i / 7) % 89) as f32 / 31. - 1.37)
            .collect::<Vec<_>>()
    };
    let transpose = |x: &[f32], rows: usize, cols: usize| {
        (0..x.len())
            .map(|i| x[i % rows * cols + i / rows])
            .collect::<Vec<_>>()
    };
    let x_raw = values(m * k, 3);
    let w_raw = values(n * k, 13);
    let dy_raw = values(m * n, 17);
    let x = Parameter::new(x_raw.clone(), vec![m, k]);
    let w = Parameter::new(w_raw.clone(), vec![n, k]);
    for dtype in [ValueDType::F32, ValueDType::BF16] {
        let y = TensorExpr::from(x.clone())
            .cast(dtype)
            .matmul(TensorExpr::from(w.clone()).cast(dtype).transpose())
            .cast(ValueDType::F32);
        let loss = (y * TensorExpr::input("dy", vec![m, n]))
            .reshape(vec![m * n])
            .reduce_sum(0);
        let mut graph = TensorGraph::new();
        let root = graph.add_expr(&loss, false);
        let graph = graph.with_gradients(root);
        let mut cpu = SimpleExecutor::new();
        let round = |v: f32| match dtype {
            ValueDType::BF16 => half::bf16::from_f32(v).to_f32(),
            ValueDType::F32 => v,
        };
        let pack = |v: &[f32], shape: Vec<usize>, format| {
            let rounded = v.iter().copied().map(round).collect::<Vec<_>>();
            Fp8Tensor::quantize(&rounded, shape, Fp8Config::calibrate(format, &rounded)?)
        };
        let a = pack(&x_raw, vec![m, k], E4M3)?;
        let at = pack(&transpose(&x_raw, m, k), vec![k, m], E4M3)?;
        let dy = pack(&dy_raw, vec![m, n], E5M2)?;
        let dyt = pack(&transpose(&dy_raw, m, n), vec![n, m], E5M2)?;
        for peak in [1.37, 5.39] {
            let mut current = w_raw.clone();
            current[0] = peak;
            w.set_values(current.clone())?;
            execute(
                &mut cpu,
                &graph,
                HashMap::from([("dy".into(), dy_raw.clone())]),
            )?;
            let b = pack(&current, vec![n, k], E4M3)?;
            let bt = pack(&transpose(&current, n, k), vec![k, n], E4M3)?;
            let loss = a
                .linear(&b)?
                .into_iter()
                .map(round)
                .zip(&dy_raw)
                .map(|(v, d)| v * d)
                .sum::<f32>();
            assert_eq!(cpu.get_value(root), Some(vec![loss]));
            let grads = cpu.get_gradients(&graph);
            let dx = dy.linear(&bt)?.into_iter().map(round).collect::<Vec<_>>();
            // Graph forms dB = Xᵀ dY first, then transposes back into W's layout.
            let db = at.linear(&dyt)?.into_iter().map(round).collect::<Vec<_>>();
            assert_eq!(grads[&x.id()], dx);
            assert_eq!(grads[&w.id()], transpose(&db, k, n));
            assert_eq!(w.values()?, current);
        }
    }
    Ok(())
}

#[test]
fn indexed_loss_and_nonselected_projection_share_one_reference_graph() -> Result<()> {
    use tnsr_core::{Executor, SimpleExecutor, tensor::IndexTensor};
    let w = Parameter::new(vec![0.2; 32 * 32], vec![32, 32]);
    let x = TensorExpr::input("x", vec![32, 32]);
    let y = x
        .matmul(w.clone())
        .matmul(TensorExpr::input("head", vec![32, 3]));
    let graph = train(y.indexed_cross_entropy_indices(IndexTensor::input("target", vec![32])));
    assert_eq!(plan(&graph)?.len(), 2);
    let mut cpu = SimpleExecutor::new();
    let feeds = HashMap::from([
        ("x".into(), vec![0.5; 32 * 32]),
        ("head".into(), [0.1, 0.2, 0.3].repeat(32)),
    ]);
    assert!(execute(&mut cpu, &graph, feeds.clone()).is_err());
    execute_with_indices(
        &mut cpu,
        &graph,
        feeds,
        HashMap::from([("target".into(), vec![0_u32; 32])]),
    )?;
    let grad = cpu.get_gradients(&graph);
    assert!(grad[&w.id()].iter().all(|v| v.is_finite() && *v != 0.));
    Ok(())
}

#[test]
fn reference_requires_an_eligible_product_and_does_not_change_default_execution() -> Result<()> {
    use tnsr_core::{Executor, SimpleExecutor};
    let mut cpu = SimpleExecutor::new();
    let small: TensorGraph<f32> = parameter(3, 3).matmul(parameter(3, 3)).into();
    assert!(execute(&mut cpu, &small, HashMap::new()).is_err());
    let graph: TensorGraph<f32> = TensorExpr::input("x", vec![32, 32])
        .matmul(parameter(32, 32))
        .into();
    let mut data = vec![0.37; 32 * 32];
    data[0] = 10.;
    let feeds = HashMap::from([("x".into(), data)]);
    let ordinary = cpu.execute(&graph, feeds.clone())?;
    let packed = execute(&mut cpu, &graph, feeds.clone())?;
    assert_ne!(ordinary, packed);
    assert_eq!(cpu.execute(&graph, feeds)?, ordinary);
    let bad = HashMap::from([("x".into(), vec![f32::INFINITY; 32 * 32])]);
    assert!(execute(&mut cpu, &graph, bad).is_err());
    Ok(())
}
