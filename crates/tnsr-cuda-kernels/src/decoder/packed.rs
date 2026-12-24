//! GGML K-block projections and embeddings. A warp decodes eight groups of
//! 32 values per block. Prefill reuses them across independent token rows.
//! Bind the same read-only storage twice, as packed U32 bytes and as
//! F16 scales. Scale offsets are in halves, even for Q6_K's
//! 210-byte blocks, whose starts need not be aligned to a U32 boundary.
use super::{index, math};
use crate::tensor::{
    BinaryOp::{Add, Mul, Sub},
    ReduceOp,
};
use crate::tile::{
    Block, DType, Dim, Expr, KernelParam, LoopCarry, ScalarBuilder, ScalarExpr as S, ScalarMemory,
    ScalarPredicate, Stmt, TileIR, TileVar,
};
use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Ord, PartialOrd)]
pub enum Format {
    Q4K,
    Q6K,
}

impl Format {
    pub fn bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }
}

fn global(name: &str) -> ScalarMemory {
    ScalarMemory::Global(name.into())
}

fn lane() -> Expr {
    Expr::ThreadIdx(Dim::X)
}

fn bits(b: &mut ScalarBuilder, at: Expr, shift: u8, bits: u8) -> TileVar {
    let dest = b.var();
    b.stmts.push(Stmt::LoadBits {
        dest,
        source: "packed".into(),
        index: at,
        shift,
        bits,
    });
    dest
}

fn join(low: TileVar, high: TileVar) -> S {
    math(Add, low, math(Mul, high, S::Constant(16.)))
}

fn unpack(
    b: &mut ScalarBuilder,
    format: Format,
    block: Expr,
    mut visit: impl FnMut(&mut ScalarBuilder, Expr, TileVar),
) {
    let base = block.clone() * format.bytes();
    let half = block * (format.bytes() / 2);
    match format {
        Format::Q4K => {
            let d = b.load(global("scales"), half.clone());
            let min = b.load(global("scales"), half + index(1));
            for group in 0..8 {
                // The first four scale/min pairs hold the other four pairs'
                // high two bits. Bytes 12..16 contain their low nibbles.
                let (scale, bias) = if group < 4 {
                    let s = bits(b, base.clone() + index(4 + group), 0, 6);
                    let m = bits(b, base.clone() + index(8 + group), 0, 6);
                    (S::Var(s), S::Var(m))
                } else {
                    let pair = base.clone() + index(8 + group);
                    let s = join(
                        bits(b, pair.clone(), 0, 4),
                        bits(b, base.clone() + index(group), 6, 2),
                    );
                    let m = join(
                        bits(b, pair, 4, 4),
                        bits(b, base.clone() + index(4 + group), 6, 2),
                    );
                    (s, m)
                };
                let at = base.clone() + index(16 + group / 2 * 32) + lane();
                let q = bits(b, at, if group % 2 == 0 { 0 } else { 4 }, 4);
                let value = b.value(math(
                    Sub,
                    math(Mul, math(Mul, d, scale), q),
                    math(Mul, min, bias),
                ));
                visit(b, index(32 * group) + lane(), value);
            }
        }
        Format::Q6K => {
            let d = b.load(global("scales"), half + index(104));
            for group in 0..8 {
                // Two halves of 128 values. Four interleaved groups share
                // two low-nibble vectors and one vector of high bit pairs.
                let low = base.clone() + index(group / 4 * 64 + group % 2 * 32) + lane();
                let high = base.clone() + index(128 + group / 4 * 32) + lane();
                let lo = bits(b, low, [0, 0, 4, 4][group % 4], 4);
                let hi = bits(b, high, [0, 2, 4, 6][group % 4], 2);
                let scale = b.var();
                b.stmts.push(Stmt::LoadByte {
                    dest: scale,
                    source: "packed".into(),
                    signed: true,
                    index: base.clone()
                        + index(192 + group * 2)
                        + Expr::FloorDiv(Box::new(lane()), 16),
                });
                let q = math(Sub, join(lo, hi), S::Constant(32.));
                let value = b.value(math(Mul, math(Mul, d, scale), q));
                visit(b, index(32 * group) + lane(), value);
            }
        }
    }
}

fn kernel(name: &str, inputs: &[&str], b: ScalarBuilder) -> TileIR {
    let params = ["packed", "scales"]
        .into_iter()
        .chain(inputs.iter().copied())
        .chain(["output"])
        .map(|name| KernelParam {
            name: name.into(),
            dtype: match name {
                "packed" | "meta" => DType::U32,
                "scales" => DType::F16,
                _ => DType::F32,
            },
            is_input: name != "output",
        })
        .collect();
    TileIR {
        kernel_name: name.into(),
        params,
        body: Block { stmts: b.stmts },
        shared_mem_bytes: 0,
    }
}

fn blocks(width: usize) -> Result<usize> {
    crate::extent(&[width])?;
    ensure!(
        width.is_multiple_of(256),
        "packed row width must be a multiple of 256"
    );
    Ok(width / 256)
}

/// One warp per (matrix row, token). The caller must launch at most
/// stride-offset matrix rows. Bias is local to the matrix. The residual has
/// the output layout and may alias it because only lane zero accesses it.
pub fn projection(
    format: Format,
    input: usize,
    stride: usize,
    offset: usize,
    bias: bool,
    residual: bool,
) -> Result<TileIR> {
    projection_tile(format, input, stride, offset, bias, residual, 1)
}

/// One warp per (matrix row, group of consecutive tokens). The launch
/// must supply complete groups. Each weight is decoded once and used by
/// all independent sums without changing any individual dot product's
/// reduction order. No intermediate matrix or shared-memory tile is needed.
pub fn projection_tile(
    format: Format,
    input: usize,
    stride: usize,
    offset: usize,
    bias: bool,
    residual: bool,
    tokens: usize,
) -> Result<TileIR> {
    let count = blocks(input)?;
    ensure!(
        matches!(tokens, 1 | 2 | 4 | 8 | 16),
        "unsupported packed token tile"
    );
    crate::extent(&[stride, tokens])?;
    crate::extent(&[input, tokens])?;
    ensure!(
        offset < stride,
        "packed projection offset exceeds output stride"
    );
    let x = Expr::BlockIdx(Dim::X);
    // Keep the original single-token address expressions. Even multiply
    // by one and add zero can change the PTX index optimization schedule.
    let y = Expr::BlockIdx(Dim::Y);
    let first = if tokens == 1 { y } else { y * tokens };
    let at = |base: &Expr, i: usize, pitch: usize| {
        if tokens == 1 {
            base.clone()
        } else {
            base.clone() + index(i * pitch)
        }
    };
    let mut b = ScalarBuilder::default();
    let sums: Vec<_> = (0..tokens).map(|_| b.var()).collect();
    let carries = sums
        .iter()
        .map(|&var| LoopCarry {
            var,
            initial: S::Constant(0.),
        })
        .collect();
    b.fold("chunk".into(), index(count), carries, |b, chunk| {
        let row = first.clone() * input + chunk.clone() * 256usize;
        unpack(b, format, x.clone() * count + chunk, |b, col, weight| {
            let base = row.clone() + col;
            for (i, &sum) in sums.iter().enumerate() {
                let value = b.load(global("input"), at(&base, i, input));
                b.set(sum, math(Add, sum, math(Mul, weight, value)));
            }
        });
        Ok(())
    })?;
    let dots: Vec<_> = sums
        .into_iter()
        .map(|sum| b.warp_reduce(sum, ReduceOp::Sum))
        .collect();
    let mut inputs = vec!["input"];
    if bias {
        inputs.push("bias");
    }
    if residual {
        inputs.push("residual");
    }
    b.when(
        ScalarPredicate::IndexLt {
            lhs: lane(),
            rhs: index(1),
        },
        |b| {
            let base = first * stride + index(offset) + x.clone();
            let bias = bias.then(|| b.load(global("bias"), x));
            for (i, mut result) in dots.into_iter().enumerate() {
                let dest = at(&base, i, stride);
                if let Some(value) = bias {
                    result = b.value(math(Add, result, value));
                }
                if residual {
                    let value = b.load(global("residual"), dest.clone());
                    result = b.value(math(Add, result, value));
                }
                b.store(global("output"), dest, result);
            }
            Ok(())
        },
    )?;
    Ok(kernel("packed_projection", &inputs, b))
}

/// Launch [width / 256, token count] one-warp blocks. The caller checks
/// that every token in meta[1 + 2*y] is a valid embedding row.
pub fn embedding(format: Format, width: usize) -> Result<TileIR> {
    let count = blocks(width)?;
    let mut b = ScalarBuilder::default();
    let x = Expr::BlockIdx(Dim::X);
    let y = Expr::BlockIdx(Dim::Y);
    b.stmts.push(Stmt::LoadIndex {
        name: "token".into(),
        source: "meta".into(),
        index: index(1) + y.clone() * 2usize,
    });
    let block = Expr::Var("token".into()) * count + x.clone();
    let dest = y * width + x * 256usize;
    unpack(&mut b, format, block, |b, col, value| {
        b.store(global("output"), dest.clone() + col, value)
    });
    Ok(kernel("packed_embedding", &["meta"], b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::ScalarBinaryOp;
    use std::collections::HashMap;

    #[test]
    fn packed_layouts_survive_optimization() -> Result<()> {
        for format in [Format::Q4K, Format::Q6K] {
            for width in [0, 127, 255, 257, usize::MAX] {
                assert!(embedding(format, width).is_err());
                assert!(projection(format, width, 768, 0, false, false).is_err());
            }
            assert!(projection(format, 256, 10, 10, false, false).is_err());
            for tile in [0, 3, usize::MAX] {
                assert!(projection_tile(format, 256, 256, 0, false, false, tile).is_err());
            }
            for mut ir in [
                embedding(format, 3584)?,
                projection(format, 3584, 4608, 4096, true, false)?,
                projection_tile(format, 3584, 4608, 4096, true, false, 8)?,
                projection_tile(format, 18944, 3584, 0, false, true, 8)?,
                projection(format, 18944, 3584, 0, false, true)?,
                projection(format, 3584, 152064, 0, false, false)?,
            ] {
                assert_eq!(ir.params[0].dtype, DType::U32);
                assert_eq!(ir.params[1].dtype, DType::F16);
                assert!(!ir.params.last().unwrap().is_input);
                ir.validate_layouts()?;
                ir.optimize_indices()?;
                ir.validate_layouts()?;
            }
        }
        Ok(())
    }

    // Evaluate a nonzero token, block and batch row on the host. Block 3
    // stresses the half-aligned (but not word-aligned) Q6_K scale load.
    fn address(expr: &Expr, lane: usize) -> usize {
        match expr {
            Expr::Const(n) => usize::try_from(*n).unwrap(),
            Expr::BlockIdx(Dim::X) => 1,
            Expr::BlockIdx(Dim::Y) => 2,
            Expr::ThreadIdx(Dim::X) => lane,
            Expr::Var(name) if name == "token" => 1,
            Expr::Mul(a, b) => address(a, lane) * address(b, lane),
            Expr::Add(a, b) => address(a, lane) + address(b, lane),
            Expr::FloorDiv(a, n) => address(a, lane) / n,
            _ => panic!("unexpected address {expr:?}"),
        }
    }

    fn value(expr: &S, regs: &HashMap<TileVar, f32>) -> f32 {
        match expr {
            S::Constant(v) => *v,
            S::Var(v) => regs[v],
            S::Binary {
                op: ScalarBinaryOp::Arithmetic(op),
                lhs,
                rhs,
            } => {
                let (l, r) = (value(lhs, regs), value(rhs, regs));
                match op {
                    Add => l + r,
                    Mul => l * r,
                    Sub => l - r,
                    _ => panic!("unexpected operation {op:?}"),
                }
            }
            _ => panic!("unexpected expression {expr:?}"),
        }
    }

    #[test]
    fn ggml_reference_groups_from_emitted_ir() -> Result<()> {
        // llama.cpp gguf 0.19.0 dequantize on the same deterministic blocks
        // as tnsr-io. The dot with [1, ..., 32] also checks lane ordering.
        for (format, expected) in [
            (
                Format::Q4K,
                [
                    59268., 9780., 78028., 22672., 80744., 122644., 100164., 12996.,
                ],
            ),
            (
                Format::Q6K,
                [4276., -188., 44013., 21369., -2444., 772., 56557., 8953.],
            ),
        ] {
            let ir = embedding(format, 512)?;
            let size = format.bytes();
            let mut bytes: Vec<u8> = (0..size).map(|i| (37 * i + 13).to_le_bytes()[0]).collect();
            match format {
                Format::Q4K => bytes[..4].copy_from_slice(&[0, 0x38, 0, 0x34]),
                Format::Q6K => bytes[208..].copy_from_slice(&[0, 0x38]),
            }
            let mut output = [f32::NAN; 256];
            for lane in 0..32 {
                let mut regs = HashMap::new();
                let at = |e| address(e, lane);
                for stmt in &ir.body.stmts {
                    let (dest, result) = match stmt {
                        Stmt::LoadIndex { index, .. } => {
                            assert_eq!(at(index), 5);
                            continue;
                        }
                        Stmt::LoadBits {
                            dest,
                            index,
                            shift,
                            bits,
                            ..
                        } => {
                            let byte = bytes[at(index) - 3 * size];
                            (dest, f32::from((byte >> shift) & ((1 << bits) - 1)))
                        }
                        Stmt::LoadByte {
                            dest,
                            index,
                            signed: true,
                            ..
                        } => (
                            dest,
                            f32::from(i8::from_le_bytes([bytes[at(index) - 3 * size]])),
                        ),
                        Stmt::LoadScalar {
                            dest,
                            source,
                            index,
                        } => {
                            assert_eq!(*source, global("scales"));
                            let start = 2 * at(index) - 3 * size;
                            (
                                dest,
                                match &bytes[start..start + 2] {
                                    [0, 0x38] => 0.5,
                                    [0, 0x34] => 0.25,
                                    _ => panic!("incorrect scale offset"),
                                },
                            )
                        }
                        Stmt::SetScalar { dest, value: expr } => (dest, value(expr, &regs)),
                        Stmt::StoreScalar { index, value, .. } => {
                            output[at(index) - 1280] = regs[value];
                            continue;
                        }
                        _ => panic!("unexpected embedding instruction {stmt:?}"),
                    };
                    regs.insert(*dest, result);
                }
            }
            for (group, expected) in output.chunks_exact(32).zip(expected) {
                let dot: f32 = group
                    .iter()
                    .zip(1_u8..=32)
                    .map(|(&w, x)| w * f32::from(x))
                    .sum();
                assert_eq!(dot, expected);
            }
        }
        Ok(())
    }
}
