use super::*;

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&x, &y) in actual.iter().zip(expected) {
        assert!((x - y).abs() < 2e-6, "{x} != {y}");
    }
}

#[test]
fn default_and_invalid_settings() {
    let cfg = MuonConfig::default();
    cfg.validate().unwrap();
    assert_eq!(cfg.steps, 5);
    close(&[cfg.momentum, cfg.update_scale(3, 100)], &[0.95, 2.0]);
    for steps in [0, 17, usize::MAX] {
        assert!(MuonConfig { steps, ..cfg }.validate().is_err());
    }
    for momentum in [-0.01, 1.0, f32::NAN, f32::INFINITY] {
        assert!(MuonConfig { momentum, ..cfg }.validate().is_err());
    }
    for lr_scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(MuonConfig { lr_scale, ..cfg }.validate().is_err());
    }
}

#[test]
fn clipped_nesterov_and_decay_match_two_step_reference() -> Result<()> {
    // Independent f64 fixtures use X times the polynomial in XᵀX.
    let config = MuonConfig {
        lr_scale: 1.5,
        ..Default::default()
    };
    let group = AdamGroup {
        weight_decay: 0.2,
        ..AdamGroup::new(0.1)
    };
    let mut w = [0.1, 0.2, -0.7, -0.5, 0.4, 0.6];
    let mut v = [1., 0., 0., 0., 1., 0.5];
    let g = [1., -2., 3., 4., 2., 1.];
    config.step([2, 3], &mut w, &g, &mut v, &group, 0.5)?;
    close(
        &w,
        &[
            0.07731079, 0.21425016, -0.7160512, -0.5329861, 0.3621183, 0.5712298,
        ],
    );
    close(&v, &[1.45, -1., 1.5, 2., 1.95, 0.975]);
    let g = [0.75, -0.5, 0., 1., 0., -0.25];
    config.step([2, 3], &mut w, &g, &mut v, &group, 1.0)?;
    close(
        &w,
        &[
            0.05135917, 0.24151689, -0.7186837, -0.5560756, 0.3279766, 0.5599908,
        ],
    );
    close(&v, &[2.1275, -1.45, 1.425, 2.9, 1.8525, 0.67625]);
    Ok(())
}

#[test]
fn short_side_gram_preserves_transpose_equivalence() -> Result<()> {
    let cfg = MuonConfig::default();
    let group = AdamGroup::new(1.0);
    let mut wide = [0.; 6];
    let mut tall = [0.; 6];
    let a = [1., 2., 3., 4., 5., 6.];
    let b = [1., 4., 2., 5., 3., 6.];
    cfg.step([2, 3], &mut wide, &a, &mut [0.; 6], &group, 1.0)?;
    cfg.step([3, 2], &mut tall, &b, &mut [0.; 6], &group, 1.0)?;
    close(
        &tall,
        &[wide[0], wide[3], wide[1], wide[4], wide[2], wide[5]],
    );
    Ok(())
}

#[test]
fn zero_direction_applies_only_decoupled_decay() -> Result<()> {
    let group = AdamGroup {
        weight_decay: 0.5,
        ..AdamGroup::new(0.25)
    };
    let mut w = [1., 2., 3., 4.];
    let mut v = [0.; 4];
    MuonConfig::default().step([2, 2], &mut w, &[1.; 4], &mut v, &group, 0.)?;
    close(&w, &[0.875, 1.75, 2.625, 3.5]);
    close(&v, &[0.; 4]);
    Ok(())
}

#[test]
fn tiny_direction_uses_additive_epsilon() -> Result<()> {
    let cfg = MuonConfig {
        steps: 1,
        momentum: 0.0,
        lr_scale: 1.0,
    };
    let mut w = [0.];
    cfg.step(
        [1, 1],
        &mut w,
        &[EPSILON],
        &mut [0.],
        &AdamGroup::new(1.0),
        1.,
    )?;
    let expected = -0.2 * (3.4445 * 0.5 - 4.775 * 0.125 + 2.0315 * 0.03125);
    close(&w, &[expected]);
    Ok(())
}

#[test]
fn malformed_or_nonfinite_updates_leave_both_buffers_intact() {
    let group = AdamGroup::new(0.1);
    let cfg = MuonConfig::default();
    let mut w = [1., f32::MAX];
    let mut v = [2., 3.];
    let mut reject = |shape, g: &[f32], settings: &AdamGroup, clip| {
        let original = (w, v);
        assert!(cfg.step(shape, &mut w, g, &mut v, settings, clip).is_err());
        assert_eq!(original, (w, v));
    };
    let g = [1., 4.];
    for shape in [[0, 2], [2, 2], [usize::MAX, 2]] {
        reject(shape, &g, &group, 1.);
    }
    reject([2, 1], &[1.], &group, 1.);
    for clip in [1.1, -0.1, f32::NAN] {
        reject([2, 1], &g, &group, clip);
    }
    for invalid in [f32::NAN, f32::INFINITY, f32::MAX] {
        reject([2, 1], &[1., invalid], &group, 1.);
    }
    reject([2, 1], &g, &AdamGroup::new(-0.1), 1.);
    // Only the second output overflows, after the first has been computed.
    let overflow = AdamGroup {
        weight_decay: 3.,
        ..AdamGroup::new(1.)
    };
    reject([2, 1], &g, &overflow, 1.);
}
