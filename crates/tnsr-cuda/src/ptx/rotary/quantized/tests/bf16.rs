//! Execute the generated staging and epilogue on the host, replacing only
//! the cooperative matrix operation with a dense FP32 reference.
use super::*;
use crate::tensor::BinaryOp;
use crate::tile::{
    Block, DType, Dim, Expr, ScalarBinaryOp, ScalarExpr, ScalarMemory, Stmt, TileVar,
};
use half::{bf16, f16};
use std::collections::HashMap;
use tnsr_io::gguf::Encoding;

const ROWS: usize = 64;
const COLS: usize = 512;
const STRIDE: usize = 75;
const OFFSET: usize = 7;

fn rounded(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

struct Case {
    data: Vec<u8>,
    input: Vec<f32>,
    bias: Vec<f32>,
    residual: Vec<f32>,
    expected: Vec<f32>,
}

impl Case {
    fn new(format: PackedFormat, tokens: usize) -> Result<Self> {
        let mut data = Vec::new();
        for i in 0..ROWS * COLS / 256 {
            let mut block: Vec<_> = (0..format.bytes())
                .map(|j| (j * 37 + i * 13 + 5).to_le_bytes()[0])
                .collect();
            match format {
                PackedFormat::Q4K => block[..4].copy_from_slice(&[0, 0x10, 0, 0x14]),
                PackedFormat::Q6K => block[208..].copy_from_slice(&[0, 0x10]),
            }
            data.extend(block);
        }
        let encoding = match format {
            PackedFormat::Q4K => Encoding::Q4K,
            PackedFormat::Q6K => Encoding::Q6K,
        };
        let weights: Vec<_> = encoding.decode(&data)?.into_iter().map(rounded).collect();
        let values = |n: usize| -> Vec<_> {
            (0..n)
                .map(|i| ((i * 13 % 997) as f32 - 498.) / 1024.)
                .collect()
        };
        let input = values(tokens * COLS);
        let bias = values(ROWS);
        let residual = values(tokens * STRIDE);
        let mut expected = vec![0.; residual.len()];
        for (t, x) in input.chunks_exact(COLS).enumerate() {
            let x: Vec<_> = x.iter().copied().map(rounded).collect();
            for (j, w) in weights.chunks_exact(COLS).enumerate() {
                let dest = t * STRIDE + OFFSET + j;
                let dot = x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
                expected[dest] = dot + bias[j] + residual[dest];
            }
        }
        Ok(Self {
            data,
            input,
            bias,
            residual,
            expected,
        })
    }
}

fn spec(format: PackedFormat) -> packed::Linear {
    packed::Linear {
        format,
        rows: ROWS,
        cols: COLS,
        stride: STRIDE,
        offset: OFFSET,
        bias: true,
        residual: true,
    }
}

#[test]
#[ignore = "requires an idle SM80+ CUDA device"]
fn bf16_cuda_matches_rounded_gguf() -> Result<()> {
    let stream = CudaContext::new(0)?.new_stream()?;
    let mut programs = Programs::new(PackedPrefill::Bf16);
    for format in [PackedFormat::Q4K, PackedFormat::Q6K] {
        let case = Case::new(format, CHUNK)?;
        let weights = PackedMatrix {
            format,
            rows: ROWS,
            cols: COLS,
            data: &case.data,
        };
        let p = programs.upload(&stream, weights, STRIDE, OFFSET, Some(&case.bias), true)?;
        let x = stream.memcpy_stod(&case.input)?;
        let r = stream.memcpy_stod(&case.residual)?;
        let mut y = stream.alloc_zeros(case.expected.len())?;
        p.apply(&stream, CHUNK, &x, Some(&r), &mut y)?;
        for (i, (&a, &b)) in stream
            .memcpy_dtov(&y)?
            .iter()
            .zip(&case.expected)
            .enumerate()
        {
            assert!((a - b).abs() <= 1e-4, "{format:?} at {i}: {a} vs {b}");
        }
    }
    Ok(())
}

#[derive(Default)]
struct Lane {
    id: usize,
    index: HashMap<String, u64>,
    reg: HashMap<TileVar, f32>,
}

impl Lane {
    fn addr(&self, e: &Expr) -> u64 {
        match e {
            Expr::Const(v) => *v as u64,
            Expr::BlockIdx(Dim::X | Dim::Y) => 1,
            Expr::ThreadIdx(Dim::X) => (self.id % 32) as u64,
            Expr::ThreadIdx(Dim::Y) => (self.id / 32) as u64,
            Expr::Var(v) => self.index[v],
            Expr::Add(a, b) => self.addr(a).wrapping_add(self.addr(b)),
            Expr::Sub(a, b) => self.addr(a).wrapping_sub(self.addr(b)),
            Expr::Mul(a, b) => self.addr(a).wrapping_mul(self.addr(b)),
            Expr::FloorDiv(a, d) => self.addr(a) / *d as u64,
            Expr::Mod(a, d) => self.addr(a) % *d as u64,
            Expr::ShiftRight(a, d) => self.addr(a) >> d,
            Expr::BitAnd(a, m) => self.addr(a) & m,
            _ => panic!("unexpected address {e:?}"),
        }
    }

    fn value(&self, e: &ScalarExpr) -> f32 {
        match e {
            ScalarExpr::Var(v) => self.reg[v],
            ScalarExpr::Constant(v) => *v,
            ScalarExpr::Binary {
                op: ScalarBinaryOp::Arithmetic(op),
                lhs,
                rhs,
            } => {
                let (a, b) = (self.value(lhs), self.value(rhs));
                match op {
                    BinaryOp::Add => a + b,
                    BinaryOp::Mul => a * b,
                    BinaryOp::Sub => a - b,
                    _ => panic!("unexpected arithmetic {op:?}"),
                }
            }
            _ => panic!("unexpected value {e:?}"),
        }
    }
}

struct Cta<'a> {
    case: &'a Case,
    lanes: Vec<Lane>,
    tiles: HashMap<TileVar, Vec<f32>>,
    output: Vec<f32>,
}

impl Cta<'_> {
    fn run(&mut self, block: &Block) {
        for stmt in &block.stmts {
            match stmt {
                Stmt::AllocTile {
                    var, rows, cols, ..
                } => {
                    self.tiles.insert(*var, vec![f32::NAN; rows * cols]);
                }
                Stmt::Zero { tile } => self.tiles.get_mut(tile).unwrap().fill(0.),
                Stmt::Barrier => {}
                Stmt::ForLoop {
                    loop_var,
                    start,
                    end,
                    body,
                    ..
                } => {
                    for i in self.lanes[0].addr(start)..self.lanes[0].addr(end) {
                        for lane in &mut self.lanes {
                            lane.index.insert(loop_var.clone(), i);
                        }
                        self.run(body);
                    }
                }
                Stmt::MatMul {
                    dest,
                    a,
                    b,
                    schedule,
                    ..
                } => {
                    assert_eq!(schedule.operand_dtype, DType::BF16);
                    let [Some(x), Some(w), Some(y)] = self.tiles.get_disjoint_mut([a, b, dest])
                    else {
                        panic!("invalid matmul operands")
                    };
                    let (left, right) = schedule.operand_layouts;
                    for (i, sum) in y.iter_mut().enumerate() {
                        for k in 0..256 {
                            *sum += x[left.offset(i / 32, k)] * w[right.offset(k, i % 32)];
                        }
                    }
                    x.fill(f32::NAN);
                    w.fill(f32::NAN);
                }
                Stmt::ConvertLayout { dest, src, .. } => {
                    self.tiles.insert(*dest, self.tiles[src].clone());
                }
                _ => {
                    for lane in &mut self.lanes {
                        let at = |e| usize::try_from(lane.addr(e)).unwrap();
                        let (dest, value) = match stmt {
                            Stmt::LetIndex { name, value } => {
                                lane.index.insert(name.clone(), lane.addr(value));
                                continue;
                            }
                            Stmt::LoadBits {
                                dest,
                                index,
                                shift,
                                bits,
                                ..
                            } => (
                                dest,
                                f32::from((self.case.data[at(index)] >> shift) & ((1 << bits) - 1)),
                            ),
                            Stmt::LoadByte {
                                dest,
                                index,
                                signed: true,
                                ..
                            } => (
                                dest,
                                f32::from(i8::from_le_bytes([self.case.data[at(index)]])),
                            ),
                            Stmt::SetScalar { dest, value } => (dest, lane.value(value)),
                            Stmt::LoadScalar {
                                dest,
                                source,
                                index,
                            } => {
                                let i = at(index);
                                let v = match source {
                                    ScalarMemory::Global(name) => match name.as_str() {
                                        "input" => self.case.input[i],
                                        "bias" => self.case.bias[i],
                                        "residual" => self.case.residual[i],
                                        "scales" => f16::from_le_bytes(
                                            self.case.data[2 * i..2 * i + 2].try_into().unwrap(),
                                        )
                                        .to_f32(),
                                        _ => panic!("unexpected load {name}"),
                                    },
                                    ScalarMemory::Shared(tile) => self.tiles[tile][i],
                                };
                                (dest, v)
                            }
                            Stmt::StoreScalar {
                                target,
                                index,
                                value,
                            } => {
                                let i = at(index);
                                match target {
                                    ScalarMemory::Shared(tile) => {
                                        let cell = &mut self.tiles.get_mut(tile).unwrap()[i];
                                        assert!(cell.is_nan(), "duplicate stage write");
                                        *cell = rounded(lane.reg[value]);
                                    }
                                    ScalarMemory::Global(name) => {
                                        assert_eq!(name, "output");
                                        assert!(self.output[i].is_nan(), "duplicate output write");
                                        self.output[i] = lane.reg[value];
                                    }
                                }
                                continue;
                            }
                            _ => panic!("unexpected lane operation {stmt:?}"),
                        };
                        lane.reg.insert(*dest, value);
                    }
                }
            }
        }
    }
}

#[test]
fn bf16_optimized_ir_matches_rounded_gguf() -> Result<()> {
    for format in [PackedFormat::Q4K, PackedFormat::Q6K] {
        let case = Case::new(format, 64)?;
        let mut ir = spec(format).bf16_ir()?;
        ir.optimize_indices()?;
        let mut cta = Cta {
            case: &case,
            tiles: HashMap::new(),
            output: vec![f32::NAN; case.expected.len()],
            lanes: (0..128)
                .map(|id| Lane {
                    id,
                    ..Lane::default()
                })
                .collect(),
        };
        // Only execute block (1, 1), exercising both nonzero base offsets.
        cta.run(&ir.body);
        for (i, (&a, &b)) in cta.output.iter().zip(&case.expected).enumerate() {
            if i / STRIDE >= 32 && (OFFSET + 32..OFFSET + 64).contains(&(i % STRIDE)) {
                assert!((a - b).abs() < 1e-6, "{format:?} at {i}: {a} vs {b}");
            } else {
                assert!(a.is_nan(), "unexpected write at {i}");
            }
        }
    }
    Ok(())
}
