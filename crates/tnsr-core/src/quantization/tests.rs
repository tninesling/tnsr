use super::*;
use crate::{
    Executor, SimpleExecutor,
    graph::{TensorGraph, TensorGraphNode},
    tensor::{Parameter, TensorExpr, ValueDType},
};
use WeightFormat::{F32, Q4_0, Q8_0};
use std::collections::HashMap;

#[test]
fn policy_uses_physical_rows_and_completed_steps() -> Result<()> {
    let policy = WeightPolicy {
        matrices: Q4_0,
        embedding: Q8_0,
    };
    let schedule = QatSchedule {
        policy,
        start_step: 2,
    };
    let schedule: QatSchedule = serde_json::from_str(&serde_json::to_string(&schedule)?)?;
    assert_eq!(schedule.at(1), WeightPolicy::F32);
    assert_eq!(schedule.at(2), policy);
    assert_eq!(schedule.at(3).for_tensor("token.weight", &[3, 32]), Q8_0);
    assert_eq!(policy.for_tensor("layer.1.qkv.weight", &[32, 64]), Q4_0);
    for shape in [
        vec![32],
        vec![2, 16],
        vec![0, 32],
        vec![32, 0],
        vec![2, 3, 32],
    ] {
        assert_eq!(policy.for_tensor("token.weight", &shape), F32);
        assert!(TensorExpr::input("x", shape).fake_quantize(Q8_0).is_err());
    }
    assert!(fake_quantize(&[1.; 32], 16, Q4_0).is_err());
    assert!(fake_quantize(&[1.; 33], 32, Q8_0).is_err());
    assert!("iq4".parse::<WeightFormat>().is_err());
    Ok(())
}

#[test]
fn rounding_uses_unrounded_scale_then_reconstructs_from_half() -> Result<()> {
    let mut w = [0.; 64];
    w[..6].copy_from_slice(&[8., -8., 0.5, -0.5, 1.5, -1.5]);
    w[32..38].copy_from_slice(&[-8., 8., 0.5, -0.5, 1.5, -1.5]);
    let y = fake_quantize(&w, 32, Q4_0)?;
    assert_eq!(y[..6], [8., -7., 0., -1., 1., -2.]);
    assert_eq!(y[32..38], [-8., 7., 1., 0., 2., -1.]);
    w[..6].copy_from_slice(&[127., -127., 0.5, -0.5, 1.5, -1.5]);
    w[32..34].copy_from_slice(&[1., -1.]);
    w[34..].fill(0.);
    let y = fake_quantize(&w, 32, Q8_0)?;
    assert_eq!(y[..6], [127., -127., 1., -1., 2., -2.]);
    assert_eq!(y[32], 127. * f16::from_f32(1. / 127.).to_f32());
    assert_ne!(y[32], 1.);
    for format in [Q4_0, Q8_0] {
        for bad in [f32::NAN, f32::INFINITY, f32::MAX, f32::MIN_POSITIVE] {
            assert!(fake_quantize(&[bad; 32], 32, format).is_err());
        }
        assert_eq!(fake_quantize(&[0.; 32], 32, format)?, vec![0.; 32]);
    }
    Ok(())
}

#[test]
fn ste_reuses_rounded_values_and_refreshes_after_update() -> Result<()> {
    for format in [Q4_0, Q8_0] {
        let mut w = vec![0.37; 32];
        w[..2].copy_from_slice(&[8., -8.]);
        let param = Parameter::new(w.clone(), vec![1, 32]);
        let x = TensorExpr::from(param.clone()).fake_quantize(format)?;
        let loss = (x.clone() * x).reshape(vec![32]).reduce_sum(0);
        let mut graph = TensorGraph::new();
        let root = graph.add_expr(&loss, true);
        assert_eq!(
            graph
                .graph
                .node_weights()
                .filter(|n| matches!(n, TensorGraphNode::FakeQuantize { .. }))
                .count(),
            1
        );
        let graph = graph.with_gradients(root);
        let mut cpu = SimpleExecutor::new();
        for peak in [8., 4.] {
            w[0] = peak;
            w[1] = -peak;
            param.set_values(w.clone())?;
            cpu.execute(&graph, HashMap::new())?;
            let grad = cpu.get_gradients(&graph);
            let expected: Vec<_> = fake_quantize(&w, 32, format)?
                .into_iter()
                .map(|v| 2. * v)
                .collect();
            assert_eq!(grad[&param.id()], expected);
            assert_eq!(param.values()?, w);
        }
    }
    Ok(())
}

#[test]
fn fake_quantization_precedes_bf16_cast_and_rejects_bad_input() -> Result<()> {
    let x = TensorExpr::input("w", vec![2, 32])
        .fake_quantize(Q8_0)?
        .cast(ValueDType::BF16);
    let mut graph = TensorGraph::new();
    graph.add_expr(&x, true);
    let mut cpu = SimpleExecutor::new();
    for values in [vec![0.; 32], vec![f32::NAN; 64]] {
        assert!(
            cpu.execute(&graph, HashMap::from([("w".into(), values)]))
                .is_err()
        );
    }
    let values: Vec<_> = (1_u16..=64).map(|i| f32::from(i) / 43.).collect();
    let expected: Vec<_> = fake_quantize(&values, 32, Q8_0)?
        .into_iter()
        .map(|x| half::bf16::from_f32(x).to_f32())
        .collect();
    assert_eq!(
        cpu.execute(&graph, HashMap::from([("w".into(), values)]))?,
        expected
    );
    Ok(())
}
