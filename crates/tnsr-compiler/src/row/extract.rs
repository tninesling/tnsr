//! Slice a row expression at proven buffer and literal boundaries.
use super::{Precision, RowLayout, RowOp};
use crate::graph::{NodeIndex, TensorGraph, TensorGraphNode as Node};
use crate::tensor::ValueDType;
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};

/// A single FP32 result that can be exported to multiple storage types.
pub struct RowProgram {
    pub ops: Vec<RowOp>,
    pub precision: Vec<Precision>,
    pub output: usize,
}

impl RowProgram {
    /// The caller proves the physical indexing of each input and any literal
    /// substitutions, including implicit promotions on load. All boundaries
    /// name logical matrix values after broadcasting. Preserve operand order
    /// and shared subexpressions, stopping at the declared boundaries.
    pub fn extract<G>(
        graph: &TensorGraph<f32, G>,
        output: NodeIndex,
        inputs: &[(NodeIndex, RowLayout)],
        literals: &[(NodeIndex, f32)],
    ) -> Result<Self> {
        let node = |n| graph.graph.node_weight(n).context("unknown row graph node");
        let shape = node(output)?.shape();
        let axis = shape
            .len()
            .checked_sub(1)
            .context("expected row dimensions")?;
        ensure!(!shape.contains(&0), "empty row graph");
        let mut reduced = shape.clone();
        reduced[axis] = 1;
        let mut ops = Vec::new();
        let mut bindings = HashMap::new();
        let sources = inputs
            .iter()
            .enumerate()
            .map(|(slot, &(n, layout))| (n, RowOp::Input { slot, layout }))
            .chain(literals.iter().map(|&(n, f)| (n, RowOp::Constant(f))));
        for (n, op) in sources {
            ensure!(
                node(n)?.shape() == shape && bindings.insert(n, ops.len()).is_none(),
                "invalid row boundary"
            );
            ops.push(op);
        }
        let mut seen = HashSet::new();
        let mut stack = vec![(output, false)];
        while let Some((n, ready)) = stack.pop() {
            if bindings.contains_key(&n) {
                continue;
            }
            let children = graph.inputs(n);
            if !ready {
                ensure!(seen.insert(n), "cyclic row program");
                stack.push((n, true));
                stack.extend(children.into_iter().rev().map(|child| (child, false)));
                continue;
            }
            let arg = |i: &NodeIndex| bindings.get(i).copied().context("unbound row operand");
            let here = node(n)?;
            let op = match (here, children.as_slice()) {
                (Node::ReduceAxis { op, axis: a, .. }, [x])
                    if *a == axis && here.shape() == &reduced && graph[*x].shape() == shape =>
                {
                    RowOp::Reduce(*op, arg(x)?)
                }
                (Node::BroadcastAxis { axis: a, .. }, [x])
                    if *a == axis && here.shape() == shape && graph[*x].shape() == &reduced =>
                {
                    RowOp::Alias(arg(x)?)
                }
                (
                    Node::Cast {
                        dtype: ValueDType::F32,
                        ..
                    },
                    [x],
                ) if here.shape() == graph[*x].shape() => RowOp::Alias(arg(x)?),
                (Node::Unary { op, .. }, [x]) if here.shape() == graph[*x].shape() => {
                    RowOp::Unary(*op, arg(x)?)
                }
                (Node::Binary { op, .. }, [x, y])
                    if here.shape() == graph[*x].shape() && here.shape() == graph[*y].shape() =>
                {
                    RowOp::Binary(*op, arg(x)?, arg(y)?)
                }
                _ => anyhow::bail!("unsupported row operation {}", here.name()),
            };
            bindings.insert(n, ops.len());
            ops.push(op);
        }
        let mut precision = vec![Precision::Ordinary; ops.len()];
        precision[inputs.len()..inputs.len() + literals.len()].fill(Precision::Inline);
        Ok(Self {
            ops,
            precision,
            output: bindings[&output],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row::{RowKernel, RowLayout::Matrix};
    use crate::tensor::{TensorExpr, UnaryOp};
    use crate::tile::{DType, Stmt};

    #[test]
    fn stable_softmax_keeps_one_exp_and_reuses_tree_storage() -> Result<()> {
        let mut graph = TensorGraph::new();
        let x = graph.add_expr(&TensorExpr::input("x", vec![3, 16]), false);
        let input = TensorExpr::node_ref(x, vec![3, 16]);
        let max = input.clone().reduce_max(1).broadcast_axis(1, 16);
        let exp = (input - max).exp();
        let sum = exp.clone().reduce_sum(1).broadcast_axis(1, 16);
        let output = graph.add_expr(&(exp / sum), false);
        let program = RowProgram::extract(&graph, output, &[(x, Matrix)], &[])?;
        assert_eq!(
            program
                .ops
                .iter()
                .filter(|op| matches!(op, RowOp::Unary(UnaryOp::Exp, _)))
                .count(),
            1
        );
        let mut kernel = RowKernel {
            name: "normalize",
            width: 16,
            lanes: 8,
            ops: &program.ops,
            precision: &program.precision,
            inputs: &[("x", DType::F32)],
            outputs: &[
                ("p", program.output, Matrix),
                ("rounded", program.output, Matrix),
            ],
        };
        let ir = kernel.lower_streamed(&[DType::F32, DType::BF16])?;
        assert_eq!(ir.shared_mem_bytes, 8 * size_of::<f32>());
        assert_eq!(
            ir.body
                .stmts
                .iter()
                .filter(|s| matches!(s, Stmt::Barrier))
                .count(),
            10
        );
        assert_eq!(kernel.lower()?.shared_mem_bytes, 2 * ir.shared_mem_bytes);
        assert!(kernel.lower_streamed(&[DType::F32]).is_err());
        let repeated = [("repeated", program.output, RowLayout::PeriodicRows(1))];
        kernel.outputs = &repeated;
        assert!(kernel.lower_streamed(&[DType::F32]).is_err());
        Ok(())
    }

    #[test]
    fn row_boundaries_preserve_axes_and_internal_casts() {
        let mut graph = TensorGraph::new();
        let x = graph.add_expr(&TensorExpr::input("x", vec![2, 8]), false);
        let input = TensorExpr::node_ref(x, vec![2, 8]);
        let cols = input.clone().reduce_sum(0).broadcast_axis(0, 2);
        let cast = input.cast(ValueDType::BF16).cast(ValueDType::F32);
        for expr in [cols, cast] {
            let out = graph.add_expr(&expr, false);
            assert!(RowProgram::extract(&graph, out, &[(x, Matrix)], &[]).is_err());
        }
        assert!(RowProgram::extract(&graph, x, &[(x, Matrix)], &[(x, 1.)]).is_err());
        assert!(RowProgram::extract(&graph, x, &[], &[]).is_err());
        assert!(
            super::super::schedule(
                &[RowOp::Input {
                    slot: 0,
                    layout: RowLayout::PeriodicRows(0)
                }],
                &[0]
            )
            .is_err()
        );
    }
}
