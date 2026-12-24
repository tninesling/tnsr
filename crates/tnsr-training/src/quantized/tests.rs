use super::*;
use MomentKind::{First, Second};

#[test]
fn packed_codes_scales_and_rounding() -> Result<()> {
    let signed = QuantizedMoment::encode(First, &[-127., 127., -0.5, 1.5, -2.5])?;
    assert_eq!(signed.scales(), &[1.]);
    assert_eq!(signed.words(), &[0x02007f81, 0x000000fe]);
    assert_eq!(signed.decode(), [-127., 127., 0., 2., -2.]);

    let variance = QuantizedMoment::encode(Second, &[255., 0., 0.01, 2.5, 3.5])?;
    assert_eq!(variance.words(), &[0x020100ff, 4]);
    assert_eq!(variance.decode(), [255., 0., 1., 2., 4.]);
    Ok(())
}

#[test]
fn blocks_are_independent_and_exactly_restorable() -> Result<()> {
    let n = BLOCK_SIZE;
    let mut values = vec![0.; 2 * n];
    values.extend_from_slice(&[0.125, -0.25, 0.5]);
    for (j, x) in values[..n].iter_mut().enumerate() {
        *x = ((j as f32) - 128.) * 3.;
    }
    let q = QuantizedMoment::encode(First, &values)?;
    assert_eq!(q.storage_bytes(), 2 * n + 4 + 3 * 4);
    assert_eq!(q.scales(), &[384. / 127., 0., 0.5 / 127.]);
    for (i, (approx, x)) in q.decode().iter().zip(&values).enumerate() {
        assert!((approx - x).abs() <= q.scales()[i / n] * 0.50001);
    }
    let restored =
        QuantizedMoment::from_parts(First, values.len(), q.words().to_vec(), q.scales().to_vec())?;
    assert_eq!(q, restored);
    Ok(())
}

#[test]
fn corrupt_or_unrepresentable_moments_are_rejected() -> Result<()> {
    assert!(QuantizedMoment::encode(First, &[]).is_err());
    assert!(QuantizedMoment::encode(First, &[f32::INFINITY]).is_err());
    assert!(QuantizedMoment::encode(Second, &[-0.1]).is_err());
    assert!(QuantizedMoment::encode(First, &[f32::from_bits(1)]).is_err());
    for (len, word, scale) in [
        (0, 0, 0.),
        (5, 0, 0.),
        (1, 128, 1.),
        (1, 256, 1.),
        (1, 1, 0.),
        (1, 1, f32::NAN),
        (1, 0, -1.),
        (1, 127, f32::MAX),
    ] {
        assert!(QuantizedMoment::from_parts(First, len, vec![word], vec![scale]).is_err());
    }
    let variance = QuantizedMoment::encode(Second, &[1.])?;
    assert!(QuantizedMoments::from_parts(variance, None).is_err());
    Ok(())
}

fn zero_adam(n: usize) -> Result<QuantizedMoments> {
    QuantizedMoments::encode(&AdamMoments {
        first: vec![0.; n],
        second: vec![0.; n],
    })
}

#[test]
fn adamw_bias_correction_clipping_decay_and_sparse_state() -> Result<()> {
    let mut state = zero_adam(3)?;
    let mut weights = [1., -1., 0.];
    let group = AdamGroup {
        weight_decay: 0.1,
        ..AdamGroup::new(0.01)
    };
    let update = AdamUpdate::new(0, 100.01, 1.)?;
    state.adamw_step(&mut weights, &[10., -0.1, 0.], &group, &update)?;
    // Before encoding, both normalized first-step directions have magnitude one.
    assert!((weights[0] - 0.989).abs() < 1e-6);
    assert!((weights[1] + 0.989).abs() < 1e-6);
    let m = state.decode();
    assert!((m.first[0] - update.gradient_scale).abs() < 1e-6);
    assert!(m.first[1] < 0. && m.second[1] > 0.);
    assert_eq!(m.second[2], 0.);
    let update = AdamUpdate::new(1, 0., 1.)?;
    state.adamw_step(&mut weights, &[0.; 3], &group, &update)?;
    assert!((weights[1] + 0.989).abs() < group.learning_rate);
    assert_eq!(weights[2], 0.);
    Ok(())
}

#[test]
fn adamw_converges_on_mixed_scale_quadratic() -> Result<()> {
    let mut w: Vec<f32> = (0..301).map(|i| (i % 11) as f32 * 0.3 - 1.5).collect();
    let mut state = zero_adam(w.len())?;
    let group = AdamGroup {
        beta2: 0.95,
        ..AdamGroup::new(0.03)
    };
    for t in 0..160 {
        let grad: Vec<_> = w
            .iter()
            .enumerate()
            .map(|(i, x)| *x * (1 + i % 3) as f32)
            .collect();
        let update = AdamUpdate::new(t, grad.iter().map(|g| g * g).sum(), 0.)?;
        state.adamw_step(&mut w, &grad, &group, &update)?;
    }
    assert!(w.iter().all(|x| x.abs() < 0.01));
    Ok(())
}

#[test]
fn muon_uses_only_first_and_matches_reference_before_packing() -> Result<()> {
    let config = MuonConfig::default();
    let group = AdamGroup::new(0.01);
    let mut q = QuantizedMoments::encode(&AdamMoments {
        first: vec![0.; 6],
        second: vec![],
    })?;
    let mut w = [0.3; 6];
    for t in 1..=4 {
        let mut full = q.decode().first;
        let mut expected = w;
        let grad = [0.1, 0.2, -0.4, t as f32, 0., 1.];
        config.step([2, 3], &mut expected, &grad, &mut full, &group, 0.5)?;
        q.muon_step([2, 3], &mut w, &grad, &group, 0.5, config)?;
        assert_eq!(w, expected);
        assert_eq!(*q.first(), QuantizedMoment::encode(First, &full)?);
        assert!(q.second().is_none());
    }
    Ok(())
}

#[test]
fn failed_step_publishes_neither_weights_nor_moments() -> Result<()> {
    let mut state = zero_adam(257)?;
    let before = state.clone();
    let mut w = [1.; 257];
    let group = AdamGroup::new(0.01);
    let update = AdamUpdate::new(0, 1., 0.)?;
    for bad in [f32::NAN, f32::INFINITY, f32::MAX] {
        let mut g = [1.; 257];
        g[256] = bad;
        assert!(state.adamw_step(&mut w, &g, &group, &update).is_err());
        assert_eq!(state, before);
        assert_eq!(w, [1.; 257]);
    }
    assert!(
        state
            .muon_step(
                [1, 257],
                &mut w,
                &[1.; 257],
                &group,
                1.,
                MuonConfig::default()
            )
            .is_err()
    );
    assert_eq!(state, before);
    Ok(())
}
