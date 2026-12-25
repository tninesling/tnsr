use super::*;
use std::collections::HashMap;
use tnsr_training::{
    AdamGroup,
    quantized::{QuantizedMoment, QuantizedMoments},
    resident::AdamUpdate,
};

fn codes(moment: &QuantizedMoment) -> Vec<f32> {
    moment
        .words()
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .take(moment.element_count())
        .map(f32::from)
        .collect()
}

fn simulate(
    weights: &[f32],
    grads: &[f32],
    state: &QuantizedMoments,
    settings: &[f32],
) -> Result<HashMap<&'static str, Vec<f32>>> {
    let n = weights.len();
    let blocks = n.div_ceil(BLOCK);
    let m = state.first();
    let v = state.second().unwrap();
    Ok(crate::test_warp::execute(
        &fused_adamw(n)?,
        blocks,
        &[
            ("weight", weights),
            ("gradient", grads),
            ("m_codes", &codes(m)),
            ("m_scales", m.scales()),
            ("v_codes", &codes(v)),
            ("v_scales", v.scales()),
            ("settings", settings),
        ],
        &[
            ("next_weight", n),
            ("next_m_codes", n),
            ("next_m_scales", blocks),
            ("next_v_codes", n),
            ("next_v_scales", blocks),
            ("health", blocks),
        ],
    ))
}

#[test]
fn fused_adamw_ir_matches_packed_cpu_updates() -> Result<()> {
    let group = AdamGroup {
        weight_decay: 0.1,
        beta2: 0.95,
        ..AdamGroup::new(0.003)
    };
    for n in [1, 31, 32, 33, 255, 256, 257, 521] {
        let mut state = QuantizedMoments::zeros(n)?;
        let mut weights = vec![0.5; n];
        for step in 0..5 {
            let grads = (0..n)
                .map(|i| {
                    if step == 0 || step == 3 {
                        0.
                    } else {
                        ((i + step * 7) % 19) as f32 * 0.25 - 2.
                    }
                })
                .collect::<Vec<_>>();
            let update = AdamUpdate::new(step, grads.iter().map(|x| x * x).sum(), 1.)?;
            let out = simulate(&weights, &grads, &state, &update.settings(&group))?;
            state.adamw_step(&mut weights, &grads, &group, &update)?;
            assert!(out["health"].iter().all(|&v| v == 0.));
            assert_eq!(out["next_weight"], weights);
            assert_eq!(out["next_m_codes"], codes(state.first()));
            assert_eq!(out["next_m_scales"], state.first().scales());
            let v = state.second().unwrap();
            assert_eq!(out["next_v_codes"], codes(v));
            assert_eq!(out["next_v_scales"], v.scales());
        }
    }
    Ok(())
}

#[test]
fn fused_adamw_health_rejects_invalid_tail() -> Result<()> {
    let settings = AdamUpdate::new(0, 1., 0.)?.settings(&AdamGroup::new(0.01));
    let state = QuantizedMoments::zeros(257)?;
    for x in [f32::NAN, f32::INFINITY, f32::MAX, f32::from_bits(20)] {
        let mut grads = [0.; 257];
        grads[256] = x;
        let out = simulate(&[1.; 257], &grads, &state, &settings)?;
        assert_eq!(out["health"][0], 0.);
        assert_ne!(out["health"][1], 0.);
    }
    Ok(())
}
