use std::collections::HashMap;
use tnsr::{
    Executor, SimpleExecutor,
    graph::{
        TensorGraph, TensorGraphNode,
        rewrite::{RewriteConfig, RewriteNumerics, optimize_expr, optimize_expr_with_numerics},
    },
    nn,
    tensor::{Parameter, TensorExpr},
};

#[test]
fn row_regrouping_is_opt_in_and_uses_one_matrix_gradient() {
    let weight = Parameter::new(
        (0..15).map(|i| (i as f32 - 7.0) / 13.0).collect(),
        vec![3, 5],
    );
    let bias = Parameter::new(vec![0.03f32; 5], vec![5]);
    let input = TensorExpr::constant(
        (0..24).map(|i| (i as f32 - 12.0) / 17.0).collect(),
        vec![2, 4, 3],
    );
    let original = nn::linear(input, weight.clone(), Some(bias.clone()));
    let kept = optimize_expr(&original, RewriteConfig::default());
    let rewritten = optimize_expr_with_numerics(
        &original,
        RewriteConfig::default(),
        RewriteNumerics::RealAlgebra,
    );
    assert_eq!(rewritten.shape(), original.shape());
    let kept_graph: TensorGraph<f32> = kept.into();
    assert!(
        kept_graph
            .graph
            .node_weights()
            .any(|n| matches!(n,TensorGraphNode::MatMul {shape}if shape.len()==3))
    );
    let mut expected = None;
    for expr in [original, rewritten] {
        let forward: TensorGraph<f32> = expr.clone().into();
        let values = SimpleExecutor::new()
            .execute(&forward, HashMap::new())
            .unwrap();
        let loss = expr.reduce_sum(2).reduce_sum(1).reduce_sum(0);
        let graph: TensorGraph<f32> = loss.into();
        let root = *graph.toposort().last().unwrap();
        let graph = graph.with_gradients(root);
        let mut cpu = SimpleExecutor::new();
        cpu.execute(&graph, HashMap::new()).unwrap();
        let gradients = cpu.get_gradients(&graph);
        if let Some((ref old_values, ref old_gradients)) = expected {
            let old_values: &Vec<f32> = old_values;
            let old_gradients: &std::collections::HashMap<usize, Vec<f32>> = old_gradients;
            for (a, b) in values.iter().zip(old_values) {
                assert!((a - b).abs() < 1e-5);
            }
            for parameter in [weight.id(), bias.id()] {
                for (a, b) in gradients[&parameter].iter().zip(&old_gradients[&parameter]) {
                    assert!((a - b).abs() < 1e-5);
                }
            }
            assert!(
                graph
                    .graph
                    .node_weights()
                    .all(|n| !matches!(n,TensorGraphNode::MatMul {shape}if shape.len()>2))
            );
        } else {
            expected = Some((values, gradients));
        }
    }
}
