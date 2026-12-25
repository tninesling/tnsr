use super::*;
use Fp8Format::{E4M3, E5M2};

// Evaluate the significand and exponent independently of the bit-level codec.
fn reference(format: Fp8Format, byte: u8) -> f32 {
    let (unit, bias) = match format {
        E4M3 => (8_u8, 7),
        E5M2 => (4, 15),
    };
    let code = byte & 0x7f;
    let exponent = i32::from(code / unit);
    let significand = f32::from(code % unit) / f32::from(unit);
    let value = match (format, code) {
        (E4M3, 127) | (E5M2, 125..=127) => f32::NAN,
        (E5M2, 124) => f32::INFINITY,
        _ if exponent == 0 => significand * 2_f32.powi(1 - bias),
        _ => (1. + significand) * 2_f32.powi(exponent - bias),
    };
    value.copysign(if byte < 128 { 1. } else { -1. })
}

#[test]
fn every_fp8_bit_pattern_decodes_correctly_and_finite_values_round_trip() {
    for format in [E4M3, E5M2] {
        for byte in 0..=u8::MAX {
            let actual = format.decode(byte);
            let expected = reference(format, byte);
            if expected.is_nan() {
                assert!(actual.is_nan());
                assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
                assert!(format.decode(format.encode(actual)).is_nan());
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{format:?} byte {byte}"
                );
                if expected.is_finite() {
                    assert_eq!(format.encode(expected), byte);
                }
            }
        }
    }
}

#[test]
fn direct_rounding_handles_all_ties_adjacent_floats_and_overflow() {
    for (format, last) in [(E4M3, 0x7e), (E5M2, 0x7b)] {
        for (sign, bit) in [(1., 0), (-1., 0x80)] {
            for lo in 0..last {
                let midpoint = (reference(format, lo) + reference(format, lo + 1)) * 0.5;
                for (x, code) in [
                    (midpoint.next_down(), lo),
                    (midpoint, lo + (lo & 1)),
                    (midpoint.next_up(), lo + 1),
                ] {
                    assert_eq!(
                        format.encode(sign * x),
                        bit | code,
                        "{format:?} {sign} * {x}"
                    );
                }
            }
            for x in [format.max_finite().next_up(), f32::MAX, f32::INFINITY] {
                assert_eq!(format.encode(sign * x), bit | last);
            }
            assert_eq!(format.encode(sign * f32::from_bits(1)), bit);
            assert_eq!(format.encode(f32::NAN.copysign(sign)), bit | 0x7f);
        }
    }
}

#[test]
fn scales_calibrate_and_validate_even_when_deserializing() -> Result<()> {
    for format in [E4M3, E5M2] {
        assert!(Fp8Config::calibrate(format, &[]).is_err());
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(Fp8Config::calibrate(format, &[0., x]).is_err());
            assert!(Fp8Config::new(format, x).is_err());
        }
        for x in [0., -0., -0.01] {
            assert!(Fp8Config::new(format, x).is_err());
            let json = serde_json::json!({"format":format,"scale":x});
            assert!(serde_json::from_value::<Fp8Config>(json).is_err());
        }
        assert_eq!(Fp8Config::calibrate(format, &[0., -0.])?.scale(), 1.);
        for x in [f32::from_bits(1), f32::MIN_POSITIVE, f32::MAX] {
            let calibrated = Fp8Config::calibrate(format, &[x])?;
            assert!(calibrated.round(x).is_finite() && calibrated.round(x) > 0.);
        }
        let peak = -format.max_finite() * 0.125;
        let config = Fp8Config::calibrate(format, &[1., peak])?;
        assert_eq!(config.scale(), 0.125);
        assert_eq!(config.format(), format);
        assert_eq!(config.round(peak * 2.), peak);
        assert!(config.round(f32::NAN).is_nan());
        assert_eq!(
            serde_json::from_str::<Fp8Config>(&serde_json::to_string(&config)?)?,
            config
        );
    }
    Ok(())
}

#[test]
fn packed_codes_share_storage_and_reconstruct_like_fake_quantization() -> Result<()> {
    let data = [0., -0., 0.125, -0.149, 0.017, 1e9];
    for format in [E4M3, E5M2] {
        let config = Fp8Config::new(format, 0.37)?;
        let tensor = Fp8Tensor::quantize(&data, vec![2, 3], config)?;
        assert_eq!(tensor.shape(), [2, 3]);
        assert_eq!(tensor.config(), config);
        assert_eq!(tensor.bytes().len(), data.len());
        assert_eq!(tensor.clone().bytes().as_ptr(), tensor.bytes().as_ptr());
        let imported = Fp8Tensor::from_bytes(tensor.bytes().to_vec(), vec![2, 3], config)?;
        for (x, value) in data.into_iter().zip(imported.dequantize()) {
            assert_eq!(config.round(x).to_bits(), value.to_bits());
        }
        for shape in [vec![usize::MAX, 2], vec![0, 1], vec![3, 3]] {
            assert!(Fp8Tensor::quantize(&data, shape.clone(), config).is_err());
            assert!(Fp8Tensor::from_bytes(vec![], shape, config).is_err());
        }
    }
    Ok(())
}

#[test]
fn mixed_format_linear_uses_transposed_weights_and_post_accumulation_scales() -> Result<()> {
    let a = Fp8Config::new(E4M3, 0.3)?;
    let b = Fp8Config::new(E5M2, 0.7)?;
    let input = Fp8Tensor::from_bytes(vec![0x38, 0x40, 0xb8, 0x00, 0x48, 0x38], vec![2, 3], a)?;
    let weight = Fp8Tensor::from_bytes(
        vec![0x40, 0x3c, 0x40, 0xbc, 0xc0, 0x00, 0x3c, 0x40, 0x40],
        vec![3, 3],
        b,
    )?;
    // [[1,2,-1],[0,4,1]] times [[2,1,2],[-1,-2,0],[1,2,2]] transposed.
    let expected = [2., -5., 3., 6., -8., 10.].map(|sum| sum * a.scale() * b.scale());
    assert_eq!(input.linear(&weight)?, expected);
    for shape in [vec![3, 2], vec![6], vec![1, 2, 3]] {
        let bad = Fp8Tensor::quantize(&[1.; 6], shape, b)?;
        assert!(input.linear(&bad).is_err());
    }
    Ok(())
}
