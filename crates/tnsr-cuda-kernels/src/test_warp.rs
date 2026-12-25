//! Host interpreter for single-warp scalar kernels. Each output must
//! be written exactly once. Packed codes are represented as individual bytes.
use crate::tensor::{ReduceOp, UnaryOp};
use crate::tile::{
    Block, Dim, Expr, ScalarBinaryOp as Op, ScalarExpr as E, ScalarMemory, ScalarPredicate,
    ScalarRounding, Stmt, TileIR, TileVar,
};
use half::f16;
use std::collections::HashMap;
const THREADS: usize = 32;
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

    fn run(
        &mut self,
        body: &Block,
        active: [bool; THREADS],
        input: &HashMap<&str, &[f32]>,
        output: &mut HashMap<&str, Vec<Option<f32>>>,
    ) {
        for stmt in &body.stmts {
            let (dest, values) = match stmt {
                Stmt::LoadScalar {
                    dest,
                    source: ScalarMemory::Global(name),
                    index,
                } => (
                    dest,
                    std::array::from_fn(|i| {
                        if active[i] {
                            input[name.as_str()][self.index(index, i)]
                        } else {
                            0.
                        }
                    }),
                ),
                Stmt::LoadByte {
                    dest,
                    source,
                    index,
                    signed,
                } => (
                    dest,
                    std::array::from_fn(|i| {
                        if !active[i] {
                            return 0.;
                        }
                        let code = input[source.as_str()][self.index(index, i)] as u8;
                        if *signed {
                            f32::from(i8::from_le_bytes([code]))
                        } else {
                            f32::from(code)
                        }
                    }),
                ),
                Stmt::If {
                    condition: ScalarPredicate::IndexLt { lhs, rhs },
                    body,
                } => {
                    self.run(
                        body,
                        std::array::from_fn(|i| {
                            active[i] && self.index(lhs, i) < self.index(rhs, i)
                        }),
                        input,
                        output,
                    );
                    continue;
                }
                Stmt::AllocTile { .. } => continue,
                Stmt::Sqrt { dest, src } => (dest, self.registers[src].map(f32::sqrt)),
                Stmt::StoreByte {
                    target,
                    index,
                    value,
                } => {
                    let dest = output.get_mut(target.as_str()).unwrap();
                    for (i, &x) in self.registers[value].iter().enumerate() {
                        if active[i] {
                            let code = (x.round_ties_even() as i32).to_le_bytes()[0];
                            assert!(
                                dest[self.index(index, i)]
                                    .replace(f32::from(code))
                                    .is_none()
                            );
                        }
                    }
                    continue;
                }
                Stmt::SetScalar { dest, value } => {
                    (dest, std::array::from_fn(|i| self.eval(value, i)))
                }
                Stmt::WarpReduce {
                    dest,
                    src,
                    op,
                    broadcast,
                } => {
                    assert!(active.iter().all(|a| *a), "divergent warp reduction");
                    let mut lanes = self.registers[src];
                    for distance in [16, 8, 4, 2, 1] {
                        lanes = std::array::from_fn(|i| match op {
                            ReduceOp::Sum => lanes[i] + lanes[i ^ distance],
                            ReduceOp::Max => max(lanes[i], lanes[i ^ distance]),
                            _ => panic!("unexpected reduction"),
                        });
                    }
                    if !broadcast {
                        lanes[1..].fill(f32::NAN);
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
                    let dest = output.get_mut(name.as_str()).unwrap();
                    for (lane, x) in self.registers[value].iter().enumerate() {
                        if active[lane] {
                            assert!(dest[self.index(index, lane)].replace(*x).is_none());
                        }
                    }
                    continue;
                }
                _ => panic!("unexpected statement {stmt:?}"),
            };
            let reg = self.registers.entry(*dest).or_insert([f32::NAN; THREADS]);
            for i in 0..THREADS {
                if active[i] {
                    reg[i] = values[i];
                }
            }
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

pub fn execute<'a>(
    ir: &TileIR,
    blocks: usize,
    inputs: &[(&str, &[f32])],
    outputs: &[(&'a str, usize)],
) -> HashMap<&'a str, Vec<f32>> {
    let inputs = inputs.iter().copied().collect();
    let mut buffers = outputs
        .iter()
        .map(|&(name, len)| (name, vec![None; len]))
        .collect::<HashMap<_, _>>();
    for block in 0..blocks {
        Machine {
            block,
            registers: HashMap::new(),
        }
        .run(&ir.body, [true; THREADS], &inputs, &mut buffers);
    }
    buffers
        .into_iter()
        .map(|(name, values)| (name, values.into_iter().map(Option::unwrap).collect()))
        .collect()
}
