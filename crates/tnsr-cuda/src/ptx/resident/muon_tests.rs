//! Run explicitly on a CUDA device before admitting the experiment.
use super::*;

fn close(a: &[f32], b: &[f32], eps: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= eps, "element {i}: {x} vs {y}");
    }
}

fn feed(owner: &mut ResidentAdam, id: usize, gradient: &[f32]) -> Result<()> {
    owner.begin_step()?;
    let mut batch = vec![0.; owner.padded_len];
    for p in &owner.parameters {
        if p.id == id {
            batch[p.range.clone()].copy_from_slice(gradient);
        } else {
            batch[p.range.clone()].fill(0.25);
        }
    }
    owner
        .stream
        .memcpy_htod(&batch, Arc::get_mut(&mut owner.gradients).unwrap())?;
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn muon_mixed_update_matches_reference_and_restores() -> Result<()> {
    let config = MuonConfig::default();
    let group = AdamGroup {
        weight_decay: 0.1,
        ..AdamGroup::new(0.03)
    };
    let mut weights = vec![0.3; 15];
    let mut velocity = vec![0.; 15];
    let matrix = Parameter::new(weights.clone(), vec![3, 5]);
    let vector = Parameter::new(vec![0.7; 3], vec![3]);
    let bias = Parameter::new(vec![-0.2; 1], vec![1]);
    let make = || {
        ResidentAdam::new_muon_with_graph_replay(
            vec![
                (matrix.clone(), 0),
                (vector.clone(), 0),
                (bias.clone(), 0),
                (matrix.clone(), 0),
            ],
            vec![group.clone()],
            vec![matrix.id()],
            config,
        )
    };
    let mut owner = make()?;
    assert_eq!(owner.variance.len(), 4);
    assert_eq!(owner.staging.variance.len(), 4);
    for step in 1..=2 {
        let grad: Vec<_> = (0..15).map(|j| ((j + step * 3) % 7) as f32 - 2.).collect();
        feed(&mut owner, matrix.id(), &grad)?;
        let result = owner.step(0.5)?;
        assert_eq!(result.timestep, step);
        let scale = 0.5 / ((grad.iter().map(|g| g * g).sum::<f32>() + 0.25).sqrt() + 1e-6);
        assert!((result.gradient_scale - scale).abs() < 1e-6);
        config.step([3, 5], &mut weights, &grad, &mut velocity, &group, scale)?;
        close(&matrix.values()?, &weights, 1e-4);
        let state = owner.moments()?;
        assert!(state[&matrix.id()].second.is_empty());
        close(&state[&matrix.id()].first, &velocity, 1e-6);
        assert!(state[&vector.id()].second.iter().all(|&v| v > 0.));
        assert!(vector.values()?[0] < 0.7);
        if step == 1 {
            let mut resumed = make()?;
            resumed.restore_moments(step, &state)?;
            assert_eq!(resumed.moments()?, state);
            owner = resumed;
        }
    }
    // Overflow in a matrix's staged decay must not publish either policy.
    let before = owner.moments()?;
    let before_bias = bias.values()?;
    let before_weights = matrix.values()?;
    owner.groups[0].weight_decay = f32::MAX;
    owner.set_learning_rate(0, 2.)?;
    feed(&mut owner, matrix.id(), &[1.; 15])?;
    assert!(owner.step(1.).is_err());
    assert_eq!(owner.timestep, 2);
    assert_eq!(owner.moments()?, before);
    assert_eq!(bias.values()?, before_bias);
    assert_eq!(matrix.values()?, before_weights);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn muon_tensor_core_projection_matches_cpu() -> Result<()> {
    let group = AdamGroup::new(0.01);
    let config = MuonConfig::default();
    for [rows, cols] in [[128, 64], [64, 128]] {
        let n = rows * cols;
        let mut expected = vec![0.; n];
        let mut velocity = vec![0.; n];
        let grad: Vec<_> = (0..n)
            .map(|i| ((i * 137 + i * i * 13) % 1009) as f32 / 504. - 1.)
            .collect();
        let matrix = Parameter::new(expected.clone(), vec![rows, cols]);
        let mut owner = ResidentAdam::new_muon_with_graph_replay(
            vec![(matrix.clone(), 0)],
            vec![group.clone()],
            vec![matrix.id()],
            config,
        )?;
        feed(&mut owner, matrix.id(), &vec![0.; n])?;
        owner.step(0.)?;
        assert_eq!(matrix.values()?, expected);
        feed(&mut owner, matrix.id(), &grad)?;
        owner.step(0.)?;
        config.step(
            [rows, cols],
            &mut expected,
            &grad,
            &mut velocity,
            &group,
            1.,
        )?;
        let got = matrix.values()?;
        let error = got
            .iter()
            .zip(&expected)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>();
        let reference = expected.iter().map(|v| v * v).sum::<f32>();
        // Compare the update itself (zero initial weights), allowing TF32 rounding.
        assert!(
            (error / reference).sqrt() < 0.01,
            "Muon error {error} vs energy {reference}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an exclusive CUDA turn"]
fn packed_adamw_and_muon_restore_and_reject_invalid_updates() -> Result<()> {
    check_packed_updates(false)
}

#[test]
#[ignore = "requires an exclusive CUDA turn"]
fn fused_packed_adamw_and_muon_restore_and_reject_invalid_updates() -> Result<()> {
    check_packed_updates(true)
}

fn check_packed_updates(fused: bool) -> Result<()> {
    use tnsr_training::{quantized::QuantizedMoments, resident::AdamUpdate};
    for use_muon in [false, true] {
        let config = MuonConfig::default();
        let group = AdamGroup {
            weight_decay: 0.1,
            ..AdamGroup::new(0.005)
        };
        let mut expected = vec![0.2; 33 * 9];
        let matrix = Parameter::new(expected.clone(), vec![33, 9]);
        let bias = Parameter::new(vec![0.5; 9], vec![9]);
        let ids = [matrix.id()];
        let create = || {
            let make = if fused {
                ResidentAdam::new_fused_packed_with_graph_replay
            } else {
                ResidentAdam::new_packed_with_graph_replay
            };
            make(
                vec![(bias.clone(), 0), (matrix.clone(), 0), (matrix.clone(), 0)],
                vec![group.clone()],
                use_muon.then_some((config, ids.as_slice())),
            )
        };
        let mut owner = create()?;
        assert!(owner.uses_packed_moments());
        let m = if fused && !use_muon { 1 } else { 297 };
        let v = if fused {
            1
        } else if use_muon {
            9
        } else {
            297
        };
        assert_eq!((owner.moment.len(), owner.staging.moment.len()), (m, m));
        assert_eq!((owner.variance.len(), owner.staging.variance.len()), (v, v));
        let mut cpu = QuantizedMoments::encode(&AdamMoments {
            first: vec![0.; 297],
            second: if use_muon { vec![] } else { vec![0.; 297] },
        })?;
        for step in 0..3 {
            let grad: Vec<_> = (0..297).map(|i| ((i + step) % 13) as f32 - 6.).collect();
            feed(&mut owner, matrix.id(), &grad)?;
            let actual = owner.step(0.)?;
            if use_muon {
                cpu.muon_step([33, 9], &mut expected, &grad, &group, 1., config)?;
            } else {
                let update = AdamUpdate::new(step, 1., 0.)?;
                cpu.adamw_step(&mut expected, &grad, &group, &update)?;
            }
            close(&matrix.values()?, &expected, 2e-4);
            let packed = owner.packed_moments()?;
            assert_eq!(packed[&matrix.id()].first().words(), cpu.first().words());
            if fused && !use_muon {
                assert_eq!(matrix.values()?, expected);
                assert_eq!(packed[&matrix.id()], cpu);
            }
            assert!(packed[&bias.id()].second().is_some());
            if step == 1 {
                let mut restored = create()?;
                restored.restore_packed_moments(actual.timestep, &packed)?;
                assert_eq!(packed, restored.packed_moments()?);
                owner = restored;
            }
        }
        let before = owner.packed_moments()?;
        let weights = matrix.values()?;
        let small = bias.values()?;
        owner.groups[0].weight_decay = f32::MAX;
        // AdamW computes (weight * decay) * lr. After three updates every
        // weight is below 0.5, so lr=2 can still give a finite result.
        let rate = 4.0;
        assert!((small[0] * owner.groups[0].weight_decay * rate).is_infinite());
        owner.set_learning_rate(0, rate)?;
        feed(&mut owner, matrix.id(), &vec![1.; 297])?;
        assert!(owner.step(1.).is_err());
        assert_eq!(owner.timestep, 3);
        assert_eq!(owner.packed_moments()?, before);
        assert_eq!(matrix.values()?, weights);
        assert_eq!(bias.values()?, small);
        owner.groups[0] = group.clone();
        feed(&mut owner, matrix.id(), &vec![1.; 297])?;
        assert_eq!(owner.step(1.)?.timestep, 4);
    }
    Ok(())
}
