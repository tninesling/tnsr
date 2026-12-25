use super::*;
use std::collections::HashMap;
use tnsr_core::{
    Executor, SimpleExecutor,
    graph::TensorGraph,
    tensor::{Parameter, TensorExpr},
};

#[test]
fn rectangular_projection_and_both_derivatives_match_ste_graph() -> Result<()> {
    // Power-of-two scales make rescaling before or after each dot equivalent.
    let (m, n, k) = (2, 4, 3);
    let x = [7., -1.23, 0.34, 2.12, -0.14, 0.75];
    let w = [
        -3.5, 1.71, 0.4, 1., 0.6, -0.1, 2., 0.5, -0.3, -2.75, -0.23, 0.85,
    ];
    let dy = [-7., 0.69, 1.89, 0.41, -0.76, 1.61, -0.72, 0.33];
    let input = Parameter::new(x.to_vec(), vec![m, k]);
    let weights = Parameter::new(w.to_vec(), vec![n, k]);
    let a = TensorExpr::from(input.clone()).fake_quantize_fp8(Fp8Config::calibrate(E4M3, &x)?)?;
    let b = TensorExpr::from(weights.clone()).fake_quantize_fp8(Fp8Config::calibrate(E4M3, &w)?)?;
    let y = a.matmul(b.transpose());
    let mut cpu = SimpleExecutor::new();
    assert_eq!(
        linear(&x, &w, m, n, k)?,
        cpu.execute(&y.clone().into(), HashMap::new())?
    );
    let upstream = TensorExpr::constant(dy.to_vec(), vec![m, n])
        .fake_quantize_fp8(Fp8Config::calibrate(E5M2, &dy)?)?;
    let loss = (y * upstream).reshape(vec![m * n]).reduce_sum(0);
    let mut graph = TensorGraph::new();
    let root = graph.add_expr(&loss, true);
    let graph = graph.with_gradients(root);
    cpu.execute(&graph, HashMap::new())?;
    let grads = cpu.get_gradients(&graph);
    let (dx, dw) = backward(&x, &w, &dy, m, n, k)?;
    assert_eq!(dx, grads[&input.id()]);
    assert_eq!(dw, grads[&weights.id()]);
    Ok(())
}

#[test]
fn packed_gradients_scale_in_autograd_operand_order() -> Result<()> {
    // Choose codes whose sum exposes a one-ulp change if scale order is reversed.
    let x = Fp8Tensor::from_bytes(vec![0x38; 3], vec![3, 1], Fp8Config::new(E4M3, 0.1)?)?;
    let w = Fp8Tensor::from_bytes(vec![0x38; 3], vec![3, 1], Fp8Config::new(E4M3, 0.1)?)?;
    let dy = Fp8Tensor::from_bytes(vec![0x3c; 9], vec![3, 3], Fp8Config::new(E5M2, 0.7)?)?;
    let (dx, dw) = packed_backward(&x, &w, &dy)?;
    let a = 3_f32 * 0.7 * 0.1;
    let b = 3_f32 * 0.1 * 0.7;
    assert_ne!(a, b);
    assert_eq!(dx, vec![a; 3]);
    assert_eq!(dw, vec![b; 3]);
    Ok(())
}

#[test]
fn fp32_master_updates_reduce_dense_regression_error() -> Result<()> {
    // Orthogonal sign matrix, dense target map, Tensor Core aligned dimensions.
    const D: usize = 32;
    let x: Vec<_> = (0..D * D)
        .map(|i| {
            if ((i / D) & (i % D)).count_ones().is_multiple_of(2) {
                1.
            } else {
                -1.
            }
        })
        .collect();
    let truth: Vec<_> = (0..D * D)
        .map(|i| ((i * 11 + i / 19) % 37) as f32 / 19. - 1.)
        .collect();
    let target: Vec<f32> = x
        .chunks_exact(D)
        .flat_map(|row| {
            truth
                .chunks_exact(D)
                .map(move |w| row.iter().zip(w).map(|(a, b)| a * b).sum::<f32>())
        })
        .collect();
    let mut weights = vec![0.; D * D];
    let mut initial = 0.;
    for step in 0..=12 {
        let pred = linear(&x, &weights, D, D, D)?;
        let residual: Vec<_> = pred.iter().zip(&target).map(|(a, b)| a - b).collect();
        let error = residual.iter().map(|v| v * v).sum::<f32>();
        if step == 0 {
            initial = error;
        }
        if step == 12 {
            assert!(
                error < initial * 0.005,
                "residual energy {error} vs {initial}"
            );
            break;
        }
        let dy: Vec<_> = residual.iter().map(|v| v / 32.).collect();
        let (_, dw) = backward(&x, &weights, &dy, D, D, D)?;
        for (master, g) in weights.iter_mut().zip(dw) {
            *master -= 0.5 * g;
        }
    }
    Ok(())
}

#[test]
fn delayed_scales_measure_clipping_and_resume_in_order() -> Result<()> {
    let mut history = ScaleHistory::delayed(E4M3, 2)?;
    let (_, first) = history.quantize(&[448.], vec![1])?;
    assert_eq!(first.config.scale(), 1.);
    assert_eq!(first.saturated, 0);
    let (_, second) = history.quantize(&[-896., 0., -0., 0.00001, 448., -447.], vec![2, 3])?;
    assert_eq!(
        second,
        ScaleMetrics {
            config: first.config,
            amax: 896.,
            count: 6,
            saturated: 1,
            rounded_to_zero: 1
        }
    );
    let saved = serde_json::to_vec(&history)?;
    let mut restored: ScaleHistory = serde_json::from_slice(&saved)?;
    for (v, expected) in [
        (224., 2.),
        (112., 2.),
        (56., 0.5),
        (f32::from_bits(1), 0.25),
    ] {
        let (a, metrics) = history.quantize(&[v], vec![1])?;
        let (b, other) = restored.quantize(&[v], vec![1])?;
        assert_eq!(metrics.config.scale(), expected);
        assert_eq!(metrics, other);
        assert_eq!(a.bytes(), b.bytes());
        assert_eq!(history, restored);
    }
    assert_eq!(
        serde_json::from_slice::<ScaleHistory>(&serde_json::to_vec(&history)?)?,
        history
    );
    Ok(())
}

#[test]
fn scale_errors_are_transactional_and_malformed_state_is_rejected() -> Result<()> {
    assert!(ScaleHistory::delayed(E5M2, 0).is_err());
    let mut history = ScaleHistory::delayed(E5M2, 1)?;
    history.quantize(&[2.], vec![1])?;
    let snapshot = history.clone();
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(history.quantize(&[v], vec![1]).is_err());
    }
    assert!(history.quantize(&[3.], vec![2]).is_err());
    assert!(history.quantize(&[], vec![0]).is_err());
    assert_eq!(history, snapshot);
    for peaks in [
        vec![1, 2],
        vec![f32::INFINITY.to_bits()],
        vec![(-1_f32).to_bits()],
        vec![f32::NAN.to_bits()],
    ] {
        let mut state = serde_json::to_value(&history)?;
        state["peak_bits"] = serde_json::json!(peaks);
        assert!(serde_json::from_value::<ScaleHistory>(state).is_err());
    }
    let mut dynamic = ScaleHistory::dynamic(E5M2);
    for peak in [0., 1., f32::MAX, f32::from_bits(1)] {
        let (_, metrics) = dynamic.quantize(&[peak], vec![1])?;
        assert_eq!(metrics.config, Fp8Config::calibrate(E5M2, &[peak])?);
    }
    Ok(())
}

#[test]
fn reject_inconsistent_matrices_and_nonfinite_math() -> Result<()> {
    assert!(linear(&[1.], &[1.], 0, 1, 1).is_err());
    assert!(linear(&[1.], &[1.], usize::MAX, 1, 2).is_err());
    assert!(linear(&[f32::MAX], &[2.], 1, 1, 1).is_err());
    assert!(backward(&[1.], &[1.], &[1., 2.], 1, 1, 1).is_err());
    assert!(backward(&[1.], &[1.], &[f32::NAN], 1, 1, 1).is_err());
    let x = pack(&[1.], 1, 1, E4M3)?;
    assert!(packed_backward(&x, &x, &x).is_err());
    let dy = pack(&[1., 2.], 1, 2, E5M2)?;
    assert!(packed_backward(&x, &x, &dy).is_err());
    Ok(())
}
