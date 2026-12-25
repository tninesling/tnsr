use super::*;
use WeightFormat::{Q4_0, Q8_0};
use tnsr_core::quantization::fake_quantize as reference;

fn simulate(input: &[f32], format: WeightFormat) -> Result<Vec<f32>> {
    assert!(input.len().is_multiple_of(64));
    let ir = fake_quantize(&[input.len() / 64, 64], format)?;
    ir.validate_layouts()?;
    assert_eq!(ir.params.len(), 2);
    assert_eq!(ir.shared_mem_bytes, 0);
    let mut outputs = crate::test_warp::execute(
        &ir,
        input.len() / THREADS,
        &[(&ir.params[0].name, input)],
        &[(&ir.params[1].name, input.len())],
    );
    Ok(outputs.remove(ir.params[1].name.as_str()).unwrap())
}

#[test]
fn rounded_weights_match_export_bits_including_signed_ties() -> Result<()> {
    for format in [Q4_0, Q8_0] {
        let limit = if format == Q4_0 { 8. } else { 127. };
        let mut input = vec![0.; 64];
        input[32] = -0.;
        for first in 0..THREADS {
            for sign in [-1., 1.] {
                let mut row = [0.; THREADS];
                row[..8].copy_from_slice(&[
                    0.5,
                    -0.5,
                    1.5,
                    -1.5,
                    0.5_f32.next_down(),
                    -0.5_f32.next_down(),
                    0.5_f32.next_up(),
                    -0.5_f32.next_up(),
                ]);
                row[first + 1..].fill(-limit * sign);
                row[first] = limit * sign;
                input.extend(row);
            }
        }
        // Many blocks with non-representable FP16 scales, including subnormals.
        let mut state = 1769_u32;
        for exp in -16..16 {
            for _ in 0..64 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let bits = (state >> 9) | 0x3f80_0000;
                input.push((f32::from_bits(bits) - 1.5) * 2_f32.powi(exp));
            }
        }
        let expected = reference(&input, 64, format)?;
        let actual = simulate(&input, format)?;
        for (i, (&x, &y)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{format:?} element {i}, {x} vs {y}"
            );
        }
    }
    Ok(())
}

#[test]
fn nonfinite_inputs_and_scale_overflow_or_underflow_poison_only_their_block() -> Result<()> {
    for format in [Q4_0, Q8_0] {
        for bad in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
        ] {
            let mut values = [0.; 64];
            values[..32].fill(0.25);
            if !bad.is_finite() {
                values[32..].fill(1.);
            }
            values[55] = bad;
            assert!(reference(&values, 64, format).is_err());
            let actual = simulate(&values, format)?;
            assert!(actual[..32].iter().all(|v| v.is_finite()));
            assert!(actual[32..].iter().all(|v| v.is_nan()));
        }
    }
    Ok(())
}

#[test]
fn refuses_partial_rows_bad_extents_and_dense_policy() {
    assert!(fake_quantize(&[2, 32], WeightFormat::F32).is_err());
    for shape in [
        vec![],
        vec![32],
        vec![2, 16],
        vec![0, 32],
        vec![1, 0],
        vec![1, 32, 32],
        vec![usize::MAX, 32],
        vec![1 << 31, 32],
    ] {
        assert!(fake_quantize(&shape, Q4_0).is_err());
    }
}
