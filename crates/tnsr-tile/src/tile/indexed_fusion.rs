//! Scalar programs with explicit access transforms and storage rounding.
use super::{DType, RegionInput, TileIR};
use crate::tensor::BinaryOp;
use anyhow::Result;

#[derive(Clone, Debug)]
pub struct Program {
    pub ops: Vec<Op>,
    pub output: usize,
}

/// Each input refers to an earlier entry in `Program::ops`.
#[derive(Clone, Debug)]
pub enum Op {
    Input(RegionInput),
    Reshape(usize, Vec<usize>),
    Permute(usize, Vec<usize>),
    Narrow {
        input: usize,
        axis: usize,
        start: usize,
        len: usize,
    },
    Broadcast {
        input: usize,
        axis: usize,
        len: usize,
    },
    Concat {
        inputs: Vec<usize>,
        axis: usize,
    },
    Binary(BinaryOp, usize, usize),
    RoundBF16(usize),
    Neg(usize),
}

impl Program {
    /// Validate the complete operand chain and return its logical result shape.
    pub fn output_shape(&self) -> Result<Vec<usize>> {
        let layout = layout::Layout::validate(self, DType::F32)?;
        Ok(layout.shapes[self.output].clone())
    }
}

mod layout;
use super::{
    Block, Dim, Expr, KernelParam, ScalarBinaryOp, ScalarBuilder, ScalarExpr, ScalarMemory,
    ScalarPredicate, Stmt, TileVar, region::input_coordinate_index,
};
use crate::tensor::UnaryOp;
use anyhow::{Context, ensure};
use std::collections::HashMap;

pub const THREADS: usize = 256;
type Coordinates = Vec<Expr>;

fn flatten(shape: &[usize], coord: &[Expr]) -> Expr {
    shape
        .iter()
        .zip(coord)
        .fold(Expr::Const(0), |addr, (&n, i)| addr * n + i.clone())
}

fn coordinates(shape: &[usize], flat: Expr) -> Coordinates {
    let mut stride = shape.iter().product::<usize>();
    shape
        .iter()
        .map(|&n| {
            stride /= n;
            if n == 1 {
                Expr::Const(0)
            } else {
                Expr::Mod(Box::new(Expr::FloorDiv(Box::new(flat.clone()), stride)), n)
            }
        })
        .collect()
}

fn shift(x: &Expr, delta: i64) -> Expr {
    if delta == 0 {
        return x.clone();
    }
    // Keep paired partition reads identical after rebasing from a stripe.
    if let Expr::Add(base, offset) = x
        && **offset == Expr::Const(-delta)
    {
        return (**base).clone();
    }
    x.clone() + Expr::Const(delta)
}

#[derive(Clone, Default)]
struct Scope {
    indices: HashMap<Expr, Expr>,
    values: HashMap<(usize, Coordinates), TileVar>,
}

/// Compile once per selected output stripe. `first..first+len` bounds
/// the coordinate on the partition axis. Other coordinates are unconstrained.
#[derive(Copy, Clone)]
struct Stripe {
    axis: usize,
    first: usize,
    len: usize,
}

struct Emitter<'a> {
    ops: &'a [Op],
    shapes: &'a [Vec<usize>],
    scratch: Option<TileVar>,
    scope: Scope,
    prefix: &'a str,
    work: usize,
}

impl Emitter<'_> {
    // Give reshapes a linear index name before decoding it back into
    // coordinates. This bounds expression growth in long chains of views.
    fn bind(&mut self, b: &mut ScalarBuilder, expr: Expr) -> Expr {
        if matches!(expr, Expr::Var(_) | Expr::Const(_)) {
            return expr;
        }
        self.scope
            .indices
            .entry(expr)
            .or_insert_with_key(|value| {
                let name = b.loop_name("indexed_coord");
                b.stmts.push(Stmt::LetIndex {
                    name: name.clone(),
                    value: value.clone(),
                });
                Expr::Var(name)
            })
            .clone()
    }

    fn reshaped(
        &mut self,
        b: &mut ScalarBuilder,
        source: usize,
        dest: usize,
        coord: &[Expr],
    ) -> Coordinates {
        let flat = self.bind(b, flatten(&self.shapes[source], coord));
        coordinates(&self.shapes[dest], flat)
    }

    fn emit(
        &mut self,
        b: &mut ScalarBuilder,
        id: usize,
        coord: &[Expr],
        stripe: Option<Stripe>,
    ) -> Result<TileVar> {
        let key = (id, coord.to_vec());
        if let Some(&v) = self.scope.values.get(&key) {
            return Ok(v);
        }
        self.work += 1;
        ensure!(self.work <= 2048, "indexed expansion too large");
        let v = match &self.ops[id] {
            Op::Input(slot) => {
                let index = input_coordinate_index(slot, coord)?;
                b.load(
                    ScalarMemory::Global(format!("{}input_{}", self.prefix, slot.value.0)),
                    index,
                )
            }
            Op::Reshape(i, _) => {
                let src = self.reshaped(b, id, *i, coord);
                self.emit(b, *i, &src, None)?
            }
            Op::Permute(i, axes) => {
                let mut src = coord.to_vec();
                for (&a, c) in axes.iter().zip(coord) {
                    src[a] = c.clone();
                }
                self.emit(b, *i, &src, None)?
            }
            Op::Narrow {
                input, axis, start, ..
            } => {
                let mut src = coord.to_vec();
                src[*axis] = shift(&src[*axis], *start as i64);
                self.emit(b, *input, &src, None)?
            }
            Op::Broadcast { input, axis, .. } => {
                let mut src = coord.to_vec();
                src[*axis] = Expr::Const(0);
                self.emit(b, *input, &src, None)?
            }
            Op::Concat { inputs, axis } => self.concat(b, inputs, *axis, coord, stripe)?,
            Op::Binary(op, a, c) => {
                let mut arg = |i: usize| {
                    let shape = &self.shapes[i];
                    if shape == &self.shapes[id] {
                        return self.emit(b, i, coord, stripe);
                    }
                    let mut src = coord[coord.len() - shape.len()..].to_vec();
                    for (idx, &n) in src.iter_mut().zip(shape) {
                        if n == 1 {
                            *idx = Expr::Const(0);
                        }
                    }
                    self.emit(b, i, &src, None)
                };
                let left = arg(*a)?;
                let right = arg(*c)?;
                b.value(ScalarExpr::binary(
                    ScalarBinaryOp::Arithmetic(*op),
                    left,
                    right,
                ))
            }
            Op::Neg(i) => {
                let x = self.emit(b, *i, coord, stripe)?;
                b.value(ScalarExpr::unary(UnaryOp::Neg, x))
            }
            Op::RoundBF16(i) => {
                let x = self.emit(b, *i, coord, stripe)?;
                b.lane_checkpoint(self.scratch.context("missing BF16 scratch")?, x)
            }
        };
        self.scope.values.insert(key, v);
        Ok(v)
    }

    fn concat(
        &mut self,
        b: &mut ScalarBuilder,
        inputs: &[usize],
        axis: usize,
        coord: &[Expr],
        stripe: Option<Stripe>,
    ) -> Result<TileVar> {
        if let Some(s) = stripe.filter(|s| s.axis == axis) {
            let mut start = 0;
            for &i in inputs {
                let end = start + self.shapes[i][axis];
                if start <= s.first && s.first + s.len <= end {
                    let mut src = coord.to_vec();
                    src[axis] = shift(&src[axis], -(start as i64));
                    return self.emit(b, i, &src, None);
                }
                start = end;
            }
        }
        // Unsigned wrapping subtraction plus a strict bound excludes values
        // on both sides of each segment, before any address is dereferenced.
        let result = b.value(ScalarExpr::Constant(0.0));
        let mut start = 0;
        for &i in inputs {
            let width = self.shapes[i][axis];
            let mut src = coord.to_vec();
            src[axis] = Expr::Sub(
                Box::new(coord[axis].clone()),
                Box::new(Expr::Const(start as i64)),
            );
            let condition = ScalarPredicate::IndexLt {
                lhs: src[axis].clone(),
                rhs: Expr::Const(width as i64),
            };
            let outer = self.scope.clone();
            b.when(condition, |b| {
                let x = self.emit(b, i, &src, None)?;
                b.set(result, x);
                Ok(())
            })?;
            self.scope = outer;
            start += width;
        }
        Ok(result)
    }
}

/// Lower to one kernel. Returns the logical thread count, with 256 threads
/// per block. Intermediate BF16 boundaries use a private slot per lane.
pub fn lower(program: &Program, dtype: DType) -> Result<(TileIR, usize)> {
    let layout = layout::Layout::validate(program, dtype)?;
    let mut b = ScalarBuilder::default();
    let mut root = program.output;
    let mut views = Vec::new();
    while let Op::Permute(i, _) | Op::Reshape(i, _) = &program.ops[root] {
        views.push(root);
        root = *i;
    }
    let mut domain = layout.shapes[root].clone();
    let split = layout.stripes(&program.ops, root);
    let parts = if let Some((a, w)) = split {
        let n = domain[a] / w;
        domain[a] = w;
        n
    } else {
        1
    };
    let extent = domain.iter().product();
    let scratch = program
        .ops
        .iter()
        .any(|op| matches!(op, Op::RoundBF16(_)))
        .then(|| b.shared(1, THREADS, DType::BF16));
    b.stmts.push(Stmt::BoundsCheck { extent });
    let mut emitter = Emitter {
        ops: &program.ops,
        shapes: &layout.shapes,
        scratch,
        scope: Scope::default(),
        prefix: "",
        work: 0,
    };
    let linear = emitter.bind(
        &mut b,
        Expr::BlockIdx(Dim::X) * THREADS + Expr::ThreadIdx(Dim::X),
    );
    let base = coordinates(&domain, linear);
    for part in 0..parts {
        let mut coord = base.clone();
        let stripe = split.map(|(axis, len)| {
            let first = part * len;
            coord[axis] = shift(&coord[axis], first as i64);
            Stripe { axis, first, len }
        });
        let value = emitter.emit(&mut b, root, &coord, stripe)?;
        for &view in views.iter().rev() {
            coord = match &program.ops[view] {
                Op::Permute(_, axes) => axes.iter().map(|&a| coord[a].clone()).collect(),
                Op::Reshape(i, _) => emitter.reshaped(&mut b, *i, view, &coord),
                _ => anyhow::bail!("not an indexed view"),
            };
        }
        let offset = flatten(&layout.shapes[program.output], &coord);
        b.store(ScalarMemory::Global("output".into()), offset, value);
    }
    Ok((
        TileIR {
            kernel_name: "indexed_fusion".into(),
            params: layout.params,
            body: Block { stmts: b.stmts },
            shared_mem_bytes: if scratch.is_some() { THREADS * 2 } else { 0 },
        },
        extent,
    ))
}

/// Inline a producer at a consumer-proved, in-bounds flat index. All
/// parameter names begin with `prefix`. Rounding checkpoints require one
/// preallocated private BF16 slot per lane in a 1D thread block.
pub fn lower_element(
    program: &Program,
    b: &mut ScalarBuilder,
    linear: Expr,
    scratch: Option<TileVar>,
    prefix: &str,
) -> Result<TileVar> {
    let layout = layout::Layout::validate(program, DType::F32)?;
    let mut emitter = Emitter {
        ops: &program.ops,
        shapes: &layout.shapes,
        scratch,
        scope: Scope::default(),
        prefix,
        work: 0,
    };
    let linear = emitter.bind(b, linear);
    let coord = coordinates(&layout.shapes[program.output], linear);
    emitter.emit(b, program.output, &coord, None)
}

#[cfg(test)]
mod tests;
