use super::*;
use crate::{
    Executor, SimpleExecutor,
    graph::{TensorGraph, TensorGraphNode},
    tensor::{Parameter, TensorExpr},
};
use Fp8Format::{E4M3, E5M2};
use std::collections::HashMap;

#[test]
fn ste_refreshes_shared_activations_and_preserves_masters() -> Result<()> {
    for format in [E4M3, E5M2] {
        let config = Fp8Config::new(format, 0.25)?;
        let mut values = vec![0.1, -0.75, 1.0625, 1.1875, -0., 100_000.];
        let param = Parameter::new(values.clone(), vec![1, 2, 3]);
        let x = TensorExpr::from(param.clone()).fake_quantize_fp8(config)?;
        let forward: TensorGraph<f32> = x.clone().into();
        let loss = (x.clone() * x).reshape(vec![6]).reduce_sum(0);
        let mut graph = TensorGraph::new();
        let root = graph.add_expr(&loss, true);
        assert_eq!(
            graph
                .graph
                .node_weights()
                .filter(|n| matches!(n, TensorGraphNode::FakeFp8 { .. }))
                .count(),
            1
        );
        let graph = graph.with_gradients(root);
        let mut cpu = SimpleExecutor::new();
        for v in [0.1, -5.8] {
            values[0] = v;
            param.set_values(values.clone())?;
            let expected = Fp8Tensor::quantize(&values, vec![1, 2, 3], config)?.dequantize();
            let actual = cpu.execute(&forward, HashMap::new())?;
            assert_eq!(actual, expected);
            assert!(actual[4].is_sign_negative());
            cpu.execute(&graph, HashMap::new())?;
            let grad = cpu.get_gradients(&graph);
            assert_eq!(
                grad[&param.id()],
                expected.iter().map(|x| 2. * x).collect::<Vec<_>>()
            );
            assert_eq!(param.values()?, values);
        }
        assert!(
            TensorExpr::input("x", vec![1, 0])
                .fake_quantize_fp8(config)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn mixed_format_linear_matches_packed_reference_and_differentiates_both_operands() -> Result<()> {
    let a = Fp8Config::new(E4M3, 0.25)?;
    let b = Fp8Config::new(E5M2, 0.5)?;
    let x = vec![0.17, 0.85, -0.41];
    let w = vec![0.75, 0.63, -0.23, 0.1, 0.42, 1.33];
    let packed_x = Fp8Tensor::quantize(&x, vec![1, 3], a)?;
    let packed_w = Fp8Tensor::quantize(&w, vec![2, 3], b)?;
    let input = Parameter::new(x, vec![1, 3]);
    let weight = Parameter::new(w, vec![2, 3]);
    let y = TensorExpr::from(input.clone())
        .fake_quantize_fp8(a)?
        .matmul(
            TensorExpr::from(weight.clone())
                .fake_quantize_fp8(b)?
                .transpose(),
        );
    let mut cpu = SimpleExecutor::new();
    assert_eq!(
        cpu.execute(&y.clone().into(), HashMap::new())?,
        packed_x.linear(&packed_w)?
    );
    let mut graph = TensorGraph::new();
    let root = graph.add_expr(&y.reshape(vec![2]).reduce_sum(0), true);
    let graph = graph.with_gradients(root);
    cpu.execute(&graph, HashMap::new())?;
    let grads = cpu.get_gradients(&graph);
    let w = packed_w.dequantize();
    assert_eq!(
        grads[&input.id()],
        (0..3).map(|k| w[k] + w[k + 3]).collect::<Vec<_>>()
    );
    assert_eq!(grads[&weight.id()], packed_x.dequantize().repeat(2));
    Ok(())
}
