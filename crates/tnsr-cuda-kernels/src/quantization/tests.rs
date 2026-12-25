//! Lockstep execution of the generated scalar statements, with a full-warp
//! butterfly for each reduction. This does not initialize a CUDA driver.
use super::*;
use crate::tile::Stmt;
use WeightFormat::{Q4_0, Q8_0};
use half::f16;
use std::collections::HashMap;
use tnsr_core::quantization::fake_quantize as reference;

type Warp = [f32; THREADS];

struct Machine {
    block: usize,
    registers: HashMap<TileVar, Warp>,
}

impl Machine {
    fn index(&self, value: &Expr, lane: usize) -> usize {
        let at = |v| self.index(v, lane);
        match value {
            Expr::Const(x) => usize::try_from(*x).unwrap(),
            Expr::BlockIdx(Dim::X) => self.block,
            Expr::ThreadIdx(Dim::X) => lane,
            Expr::BitAnd(x, mask) => at(x) & usize::try_from(*mask).unwrap(),
            Expr::Mul(a, b) => at(a) * at(b),
            Expr::Add(a, b) => at(a) + at(b),
            _ => panic!("unexpected index {value:?}"),
        }
    }

    fn eval(&self, value: &E, lane: usize) -> f32 {
        let at = |v| self.eval(v, lane);
        match value {
            E::Constant(x) => *x,
            E::Var(key) => self.registers[key][lane],
            E::Unary {
                op: UnaryOp::Neg,
                value,
            } => -at(value),
            E::Binary { op, lhs, rhs } => match op {
                Op::AddRn => at(lhs) + at(rhs),
                Op::SubRn => at(lhs) - at(rhs),
                Op::MulRn => at(lhs) * at(rhs),
                Op::DivRn => at(lhs) / at(rhs),
                Op::Max => max(at(lhs), at(rhs)),
                _ => panic!("unexpected operation {op:?}"),
            },
            E::Select {
                condition,
                then_value,
                else_value,
            } => {
                let take = match condition.as_ref() {
                    ScalarPredicate::Equal { lhs, rhs } => at(lhs) == at(rhs),
                    ScalarPredicate::IndexLt { lhs, rhs } => {
                        self.index(lhs, lane) < self.index(rhs, lane)
                    }
                };
                at(if take { then_value } else { else_value })
            }
            _ => panic!("unexpected expression {value:?}"),
        }
    }

    fn execute(&mut self, ir: &TileIR, input: &[f32], output: &mut [Option<f32>]) {
        for stmt in &ir.body.stmts {
            let (dest, values) = match stmt {
                Stmt::LoadScalar {
                    dest,
                    source: ScalarMemory::Global(name),
                    index,
                } => {
                    assert_eq!(name, &ir.params[0].name);
                    (dest, std::array::from_fn(|i| input[self.index(index, i)]))
                }
                Stmt::SetScalar { dest, value } => {
                    (dest, std::array::from_fn(|i| self.eval(value, i)))
                }
                Stmt::WarpReduce {
                    dest,
                    src,
                    op,
                    broadcast: true,
                } => {
                    let mut lanes = self.registers[src];
                    for distance in [16, 8, 4, 2, 1] {
                        lanes = std::array::from_fn(|i| match op {
                            ReduceOp::Sum => lanes[i] + lanes[i ^ distance],
                            ReduceOp::Max => max(lanes[i], lanes[i ^ distance]),
                            _ => panic!("unexpected reduction"),
                        });
                    }
                    (dest, lanes)
                }
                Stmt::RoundScalar { dest, src, mode } => (
                    dest,
                    self.registers[src].map(|x| match mode {
                        ScalarRounding::Fp8(format) => format.decode(format.encode(x)),
                        ScalarRounding::F16 => f16::from_f32(x).to_f32(),
                        ScalarRounding::Trunc => x.trunc(),
                        ScalarRounding::NearestAway => x.round(),
                    }),
                ),
                Stmt::StoreScalar {
                    target: ScalarMemory::Global(name),
                    index,
                    value,
                } => {
                    assert_eq!(name, &ir.params[1].name);
                    for (lane, x) in self.registers[value].iter().enumerate() {
                        assert!(output[self.index(index, lane)].replace(*x).is_none());
                    }
                    continue;
                }
                _ => panic!("unexpected statement {stmt:?}"),
            };
            self.registers.insert(*dest, values);
        }
    }
}

// PTX max treats positive zero as larger than negative zero.
fn max(a: f32, b: f32) -> f32 {
    if a == 0. && b == 0. {
        f32::from_bits(a.to_bits() & b.to_bits())
    } else {
        a.max(b)
    }
}

fn simulate(input: &[f32], format: WeightFormat) -> Result<Vec<f32>> {
    assert!(input.len().is_multiple_of(64));
    let ir = fake_quantize(&[input.len() / 64, 64], format)?;
    ir.validate_layouts()?;
    assert_eq!(ir.params.len(), 2);
    assert_eq!(ir.shared_mem_bytes, 0);
    let mut output = vec![None; input.len()];
    for block in 0..input.len() / THREADS {
        Machine {
            block,
            registers: HashMap::new(),
        }
        .execute(&ir, input, &mut output);
    }
    Ok(output.into_iter().map(Option::unwrap).collect())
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
