use super::*;
use crate::fp8::execute;
use tnsr_core::{
    Executor,
    fp8::Fp8Format::{E4M3, E5M2},
    graph::WithGrad,
    tensor::{Parameter, TensorExpr},
};

fn projection() -> TensorGraph<f32> {
    TensorExpr::input("x", vec![32, 32])
        .matmul(TensorExpr::input("w", vec![32, 32]))
        .into()
}

fn sample(peak: f32) -> HashMap<String, Vec<f32>> {
    let mut x = vec![0.; 32 * 32];
    x[..4].copy_from_slice(&[peak, -0.00001, 0., -0.]);
    let w = (0..32 * 32)
        .map(|i| if i % 33 == 0 { 1. } else { 0. })
        .collect();
    HashMap::from([("x".into(), x), ("w".into(), w)])
}

#[test]
fn delayed_forward_counts_clipping_and_underflow() -> Result<()> {
    assert!(ScaleState::delayed(0).is_err());
    let graph = projection();
    let mut cpu = SimpleExecutor::new();
    let mut dynamic = ScaleState::dynamic();
    let mut delayed = ScaleState::delayed(2)?;
    for (peak, scale, clipped) in [
        (448., 1., 0),
        (-896., 1., 1),
        (224., 2., 0),
        (112., 2., 0),
        (56., 0.5, 0),
    ] {
        let ordinary = execute(&mut cpu, &graph, sample(peak))?;
        let (current, _) = execute_with_scaling(
            &mut cpu,
            &graph,
            sample(peak),
            IndexInputs::new(),
            &mut dynamic,
        )?;
        assert_eq!(current, ordinary);
        let (out, stats) = execute_with_scaling(
            &mut cpu,
            &graph,
            sample(peak),
            IndexInputs::new(),
            &mut delayed,
        )?;
        assert_eq!(stats.len(), 2);
        let m = stats
            .iter()
            .find(|r| matches!(&graph[r.source], Node::Input { name: "x", .. }))
            .unwrap()
            .metrics;
        assert_eq!(m.config.format(), E4M3);
        assert_eq!(m.config.scale(), scale);
        assert_eq!(m.amax, peak.abs());
        assert_eq!(
            (m.count, m.saturated, m.rounded_to_zero),
            (1024, clipped, 1)
        );
        if clipped > 0 {
            assert!((out[0] + 448.).abs() < 1e-4);
            assert!((current[0] + 896.).abs() < 1e-4);
        }
    }
    assert_eq!(delayed.samples(), 5);
    Ok(())
}

fn backward() -> (TensorGraph<f32, WithGrad>, [usize; 2]) {
    let x = Parameter::new(vec![0.25; 32 * 64], vec![32, 64]);
    let w = Parameter::new(vec![0.5; 32 * 64], vec![32, 64]);
    let y = TensorExpr::from(x.clone()).matmul(TensorExpr::from(w.clone()).transpose());
    let loss = (y * TensorExpr::input("dy", vec![32, 32]))
        .reshape(vec![1024])
        .reduce_sum(0);
    let mut graph = TensorGraph::new();
    let root = graph.add_expr(&loss, false);
    (graph.with_gradients(root), [x.id(), w.id()])
}

#[test]
fn gradient_history_advances_once_and_survives_cold_restart() -> Result<()> {
    let (graph, ids) = backward();
    let mut scales = ScaleState::delayed(1)?;
    let mut cpu = SimpleExecutor::new();
    let feed = |peak| {
        let mut dy = vec![0.; 1024];
        dy[..2].copy_from_slice(&[peak, 1e-8]);
        HashMap::from([("dy".into(), dy)])
    };
    execute(&mut cpu, &graph, feed(57344.))?;
    let baseline = cpu.get_gradients(&graph);
    execute_with_scaling(
        &mut cpu,
        &graph,
        feed(57344.),
        IndexInputs::new(),
        &mut scales,
    )?;
    assert_eq!(cpu.get_gradients(&graph), baseline);
    let checkpoint = serde_json::to_vec(&scales)?;
    let (cold, other_ids) = backward();
    let mut replay = SimpleExecutor::new();
    let mut restored = serde_json::from_slice(&checkpoint)?;
    for (peak, scale, clipped) in [(114688., 1., 1), (14336., 2., 0), (3584., 0.25, 0)] {
        let (result, stats) = execute_with_scaling(
            &mut cpu,
            &graph,
            feed(peak),
            IndexInputs::new(),
            &mut scales,
        )?;
        let (other, metrics) = execute_with_scaling(
            &mut replay,
            &cold,
            feed(peak),
            IndexInputs::new(),
            &mut restored,
        )?;
        assert_eq!(result, other);
        assert_eq!(stats, metrics);
        assert_eq!(stats.len(), 3);
        let dy = stats
            .iter()
            .find(|x| x.metrics.config.format() == E5M2)
            .unwrap()
            .metrics;
        assert_eq!(dy.config.scale(), scale);
        assert_eq!(
            (dy.count, dy.saturated, dy.rounded_to_zero),
            (1024, clipped, 1)
        );
        let (a, b) = (cpu.get_gradients(&graph), replay.get_gradients(&cold));
        for (id, other_id) in ids.into_iter().zip(other_ids) {
            assert_eq!(a[&id], b[&other_id]);
        }
        assert_eq!(serde_json::to_vec(&scales)?, serde_json::to_vec(&restored)?);
    }
    Ok(())
}

#[test]
fn checkpoint_recomputation_does_not_recalibrate_primals() -> Result<()> {
    let weight = || Parameter::new(vec![0.125; 32 * 32], vec![32, 32]);
    let y = TensorExpr::input("x", vec![32, 32])
        .matmul(weight())
        .matmul(weight());
    let mut graph = TensorGraph::new();
    let root = graph.add_expr(&y.mean_all(), false);
    let graph = graph.with_gradients(root);
    let step = graph
        .matmul_vjps()
        .unwrap()
        .iter()
        .find(|v| v.lhs_gradient.is_none())
        .unwrap();
    let (checkpoint, stats) = graph.clone().checkpoint_activations(&[step.forward])?;
    assert_eq!(stats.recomputed_nodes, 1);
    let mut cpu = SimpleExecutor::new();
    let mut normal = ScaleState::delayed(1)?;
    let mut recomputed = ScaleState::delayed(1)?;
    for x in [1., 10., 0.25] {
        let feed = || HashMap::from([("x".into(), vec![x; 1024])]);
        let (_, a) =
            execute_with_scaling(&mut cpu, &graph, feed(), IndexInputs::new(), &mut normal)?;
        let grads = cpu.get_gradients(&graph);
        let (_, b) = execute_with_scaling(
            &mut cpu,
            &checkpoint,
            feed(),
            IndexInputs::new(),
            &mut recomputed,
        )?;
        assert_eq!(grads, cpu.get_gradients(&checkpoint));
        assert_eq!(a.len(), b.len());
        assert!(a.iter().all(|v| b.contains(v)));
    }
    Ok(())
}

#[test]
fn rejected_scaling_steps_never_publish_partial_histories() -> Result<()> {
    let graph = projection();
    let mut cpu = SimpleExecutor::new();
    let mut scales = ScaleState::delayed(2)?;
    execute_with_scaling(
        &mut cpu,
        &graph,
        sample(448.),
        IndexInputs::new(),
        &mut scales,
    )?;
    let before = scales.clone();
    let mut bad = sample(224.);
    bad.get_mut("w").unwrap()[0] = f32::NAN;
    assert!(execute_with_scaling(&mut cpu, &graph, bad, IndexInputs::new(), &mut scales).is_err());
    assert_eq!(before, scales);
    for case in 0..5 {
        let mut saved = serde_json::to_value(&scales)?;
        match case {
            0 => saved["operands"][0]["shape"][1] = 64.into(),
            1 => saved["operands"][0]["history"]["format"] = "e5m2".into(),
            2 => saved["operands"][1] = saved["operands"][0].clone(),
            3 => saved["window"] = 1.into(),
            _ => saved["samples"] = 2.into(),
        }
        let mut restored: ScaleState = serde_json::from_value(saved)?;
        let untouched = restored.clone();
        assert!(
            execute_with_scaling(
                &mut cpu,
                &graph,
                sample(448.),
                IndexInputs::new(),
                &mut restored
            )
            .is_err()
        );
        assert_eq!(untouched, restored);
    }
    Ok(())
}
