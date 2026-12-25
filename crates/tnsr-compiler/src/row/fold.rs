//! Counted folds keep code size independent of the number of columns.
//! Launch one block per row with exactly `lanes` threads in X.
use crate::tensor::{BinaryOp, ReduceOp, UnaryOp};
use crate::tile::{
    Block, DType, Dim, Expr, KernelParam, LoopCarry, ScalarBinaryOp as Op, ScalarBuilder,
    ScalarExpr as F, ScalarMemory as Mem, ScalarPredicate, TileIR, TileVar, row_tree::RowTree,
};
use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Lane zero visits columns from left to right.
    Serial,
    /// Each lane folds a strided subsequence before a halving tree.
    Tree,
}

pub struct RowFold {
    width: usize,
    lanes: usize,
    tree: RowTree,
    scratch: TileVar,
    body: ScalarBuilder,
}

fn lt(lhs: Expr, rhs: usize) -> ScalarPredicate {
    ScalarPredicate::IndexLt {
        lhs,
        rhs: Expr::Const(rhs as i64),
    }
}
fn lane() -> Expr {
    Expr::ThreadIdx(Dim::X)
}
fn row() -> Expr {
    Expr::BlockIdx(Dim::X)
}

/// Build a single counted loop. Only scalar work is legal inside the callback.
/// In particular it may be called under a divergent final-iteration guard.
fn columns(
    b: &mut ScalarBuilder,
    width: usize,
    stride: usize,
    carries: Vec<LoopCarry>,
    body: impl FnOnce(&mut ScalarBuilder, Expr) -> Result<()>,
) -> Result<()> {
    let name = b.loop_name("column");
    b.fold(
        name,
        Expr::Const(width.div_ceil(stride) as i64),
        carries,
        |b, i| {
            if stride == 1 {
                return body(b, i);
            }
            let col = i * stride + lane();
            if width.is_multiple_of(stride) {
                body(b, col)
            } else {
                b.when(lt(col.clone(), width), |b| body(b, col))
            }
        },
    )
}

impl RowFold {
    pub fn new(width: usize, lanes: usize) -> Result<Self> {
        ensure!((1..=1 << 24).contains(&width), "invalid fold width");
        let tree = RowTree::new(lanes)?;
        let mut body = ScalarBuilder::default();
        let scratch = tree.scratch(&mut body);
        Ok(Self {
            width,
            lanes,
            tree,
            scratch,
            body,
        })
    }

    /// All lanes must enter the fold together. Map only valid columns to FP32.
    /// Each result is broadcast and fenced before the next stage reuses scratch.
    pub fn reduce(
        &mut self,
        op: ReduceOp,
        order: Order,
        map: impl FnOnce(&mut ScalarBuilder, Expr) -> Result<TileVar>,
    ) -> Result<TileVar> {
        let (identity, combine, tree_op) = match op {
            ReduceOp::Max => (f32::NEG_INFINITY, Op::Max, ReduceOp::Max),
            ReduceOp::Sum | ReduceOp::Mean => (0., Op::AddRn, ReduceOp::Sum),
        };
        let b = &mut self.body;
        let stride = if order == Order::Serial {
            1
        } else {
            self.lanes
        };
        let acc = b.var();
        let fold = |b: &mut ScalarBuilder| {
            columns(
                b,
                self.width,
                stride,
                vec![LoopCarry {
                    var: acc,
                    initial: F::Constant(identity),
                }],
                |b, c| {
                    let v = map(b, c)?;
                    b.set(acc, F::binary(combine, acc, v));
                    Ok(())
                },
            )
        };
        let result = match order {
            Order::Serial => {
                let slot = Mem::Shared(self.scratch);
                b.when(lt(lane(), 1), |b| {
                    fold(b)?;
                    b.store(slot.clone(), Expr::Const(0), acc);
                    Ok(())
                })?;
                b.barrier();
                let v = b.load(slot, Expr::Const(0));
                b.barrier();
                v
            }
            Order::Tree => {
                fold(b)?;
                self.tree.reduce_partial(b, self.scratch, acc, tree_op)?
            }
        };
        if op == ReduceOp::Mean {
            Ok(b.value(F::binary(Op::DivRn, result, F::Constant(self.width as f32))))
        } else {
            Ok(result)
        }
    }

    /// Each column is visited once. The body must have no collectives.
    pub fn map(&mut self, body: impl FnOnce(&mut ScalarBuilder, Expr) -> Result<()>) -> Result<()> {
        columns(&mut self.body, self.width, self.lanes, vec![], body)
    }
    pub fn builder(&mut self) -> &mut ScalarBuilder {
        &mut self.body
    }
    pub fn finish(self, name: &str, params: Vec<KernelParam>) -> Result<TileIR> {
        let ir = TileIR {
            kernel_name: name.into(),
            params,
            body: Block {
                stmts: self.body.stmts,
            },
            shared_mem_bytes: self.tree.scratch_bytes(),
        };
        ir.validate_layouts()?;
        Ok(ir)
    }
}

/// Compare integer coordinates directly, even beyond exact FP32 integer range.
pub fn indicator(col: Expr, target: Expr) -> F {
    let zero = F::Constant(0.);
    F::select(
        ScalarPredicate::IndexLt {
            lhs: col.clone(),
            rhs: target.clone(),
        },
        zero.clone(),
        F::select(
            ScalarPredicate::IndexLt {
                lhs: target,
                rhs: col,
            },
            zero,
            F::Constant(1.),
        ),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossPass {
    Forward,
    Backward,
}

/// Opt-in reference lowering using only ordinary Tile statements. Targets must
/// be valid U32 columns. The guard also prevents an invalid indirect read.
/// Only the maximum may change its reduction order. The exponential sum
/// follows the increasing-column FP32 recurrence in both passes.
pub fn indexed_cross_entropy(
    width: usize,
    lanes: usize,
    logits: DType,
    maximum_order: Order,
    pass: LossPass,
) -> Result<TileIR> {
    ensure!(
        matches!(logits, DType::BF16 | DType::F32),
        "invalid logits type"
    );
    let mut program = RowFold::new(width, lanes)?;
    let read = |b: &mut ScalarBuilder, c| b.gather(Mem::Global("logits".into()), row(), width, c);
    let max = program.reduce(ReduceOp::Max, maximum_order, |b, c| Ok(read(b, c)))?;
    let exp =
        |b: &mut ScalarBuilder, c| F::unary(UnaryOp::Exp, F::binary(Op::SubRn, read(b, c), max));
    let sum = program.reduce(ReduceOp::Sum, Order::Serial, |b, c| {
        let v = exp(b, c);
        Ok(b.value(v))
    })?;
    let mut inputs = vec![("logits", logits), ("targets", DType::U32)];
    let output = Mem::Global("output".into());
    let b = program.builder();
    let target = b.load_index("target", "targets", row());
    let name = match pass {
        LossPass::Forward => {
            b.when(lt(lane(), 1), |b| {
                b.when(lt(target.clone(), width), |b| {
                    let selected = read(b, target);
                    // Match the original loss epilogue. The log2-to-ln
                    // scale can contract with the final addition on CUDA.
                    // The exponential accumulation above stays ordered.
                    let loss = b.value(F::binary(
                        Op::Arithmetic(BinaryOp::Add),
                        F::binary(Op::SubRn, max, selected),
                        F::unary(UnaryOp::Log, sum),
                    ));
                    b.store(output, row(), loss);
                    Ok(())
                })
            })?;
            "fold_loss"
        }
        LossPass::Backward => {
            inputs.push(("grad_output", DType::F32));
            let dy = b.load(Mem::Global("grad_output".into()), row());
            program.map(|b, c| {
                let p = F::binary(Op::Arithmetic(BinaryOp::Div), exp(b, c.clone()), sum);
                let delta = F::binary(Op::SubRn, p, indicator(c.clone(), target));
                let grad = b.value(F::binary(Op::MulRn, delta, dy));
                b.store(output, row() * width + c, grad);
                Ok(())
            })?;
            "fold_grad"
        }
    };
    inputs.push(("output", DType::F32));
    program.finish(
        name,
        inputs
            .into_iter()
            .map(|(name, dtype)| KernelParam {
                name: name.into(),
                dtype,
                is_input: name != "output",
            })
            .collect(),
    )
}
