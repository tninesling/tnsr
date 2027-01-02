//! Inline exclusive, cheap matrix operands with bounded recomputation. Native
//! BF16 staging supplies the output cast of each producer, including in tails.
use crate::{
    graph::{NodeIndex, TensorGraph, TensorGraphNode as N},
    tensor::{UnaryOp, ValueDType},
    tile::{
        DType, MatMulPlan, MatMulRegion, MatMulSchedule, RegionInput, RegionValue, VirtualTensor,
        indexed_fusion::{Op, Program},
    },
};
use petgraph::Direction;
use std::collections::{HashMap, HashSet};

pub struct Product {
    pub members: Vec<NodeIndex>,
    pub inputs: Vec<NodeIndex>,
    pub operands: [Program; 2],
    pub matrix: MatMulRegion,
}

/// Disallow escaping producers, storage changes and large fanout from tiling.
/// Each additional column tile rereads the left producer and vice versa.
pub fn candidate<G>(
    graph: &TensorGraph<f32, G>,
    node: NodeIndex,
    dtypes: &HashMap<NodeIndex, ValueDType>,
    reserved: &HashSet<NodeIndex>,
    schedule: impl FnOnce(usize, usize, usize) -> MatMulSchedule,
) -> Option<Product> {
    let bf16 = |n: &NodeIndex| dtypes.get(n) == Some(&ValueDType::BF16);
    if !matches!(graph[node], N::MatMul { .. }) || !bf16(&node) || reserved.contains(&node) {
        return None;
    }
    let [a, b] = graph.inputs(node).try_into().ok()?;
    let cheap = |x: NodeIndex| {
        !reserved.contains(&x)
            && matches!(
                graph[x],
                N::Binary { .. }
                    | N::Unary {
                        op: UnaryOp::Neg,
                        ..
                    }
            )
            && graph
                .graph
                .neighbors_directed(x, Direction::Outgoing)
                .eq([node])
    };
    if a == b || !(cheap(a) || cheap(b)) {
        return None;
    }
    let mut matrix = MatMulRegion::from_graph(graph, node, vec![], vec![node]).ok()?;
    let (m, n, k) = (matrix.m, matrix.n, matrix.k);
    if m > 64
        || n > 64
        || k > 256
        || matrix
            .batch_shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))?
            > 65535
    {
        return None;
    }
    matrix.schedule = schedule(m, n, k);
    if matrix.schedule.plan != MatMulPlan::TensorCoreBF16 {
        return None;
    }
    let mut members = vec![node];
    let mut inputs = vec![];
    let operands = [a, b].map(|x| {
        let mut ops = vec![];
        let mut input = |n: NodeIndex| {
            let shape = graph[n].shape().clone();
            ops.push(Op::Input(RegionInput {
                node: n,
                value: RegionValue(ops.len()),
                tensor: VirtualTensor::identity(n, shape.clone(), DType::BF16),
                source_shape: shape,
            }));
            inputs.push(n);
        };
        if cheap(x) {
            members.push(x);
            for i in graph.inputs(x) {
                input(i);
            }
            match graph[x] {
                N::Binary { op, .. } => ops.push(Op::Binary(op, 0, 1)),
                N::Unary { .. } => ops.push(Op::Neg(0)),
                _ => unreachable!(),
            }
        } else {
            input(x);
        }
        Program {
            output: ops.len() - 1,
            ops,
        }
    });
    if !inputs.iter().all(bf16) {
        return None;
    }
    // Screen the selected schedule before the execution plan skips a producer.
    matrix.lower_with_producers(&operands).ok()?;
    Some(Product {
        members,
        inputs,
        operands,
        matrix,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        graph::mixed::value_dtypes,
        tensor::TensorExpr,
        tile::{MatMulCapabilities, MatMulPrecision, Stmt},
    };

    fn schedule(m: usize, n: usize, k: usize) -> MatMulSchedule {
        MatMulSchedule::select_for_dtype(
            m,
            n,
            k,
            DType::BF16,
            MatMulCapabilities {
                tf32: false,
                f16: false,
                bf16: true,
            },
            MatMulPrecision::NativeHalf,
        )
    }

    #[test]
    fn exclusive_operands_are_lowered_inside_k_loop_with_tail_guards() -> anyhow::Result<()> {
        let a = |s| TensorExpr::input(s, vec![2, 33, 48]).cast(ValueDType::BF16);
        let b = |s| TensorExpr::input(s, vec![2, 48, 31]).cast(ValueDType::BF16);
        let mut g = TensorGraph::<f32>::new();
        let mm = g.add_expr(&(a("a") + a("b")).matmul(b("c") * b("d")), false);
        let dtypes = value_dtypes(&g);
        let selected =
            candidate(&g, mm, &dtypes, &HashSet::new(), schedule).expect("eligible product");
        assert_eq!(selected.members.len(), 3);
        assert_eq!(selected.inputs.len(), 4);
        let mut ir = selected.matrix.lower_with_producers(&selected.operands)?;
        ir.optimize_indices()?;
        ir.validate_layouts()?;
        assert_eq!(ir.params.len(), 5);
        let body = ir
            .body
            .stmts
            .iter()
            .find_map(|s| match s {
                Stmt::ForLoop { body, .. } => Some(body),
                _ => None,
            })
            .expect("contraction loop");
        assert_eq!(
            body.stmts
                .iter()
                .filter(|s| matches!(s, Stmt::If { .. }))
                .count(),
            2
        );
        assert!(body.stmts.iter().any(|s| matches!(s, Stmt::MatMul { .. })));
        assert!(
            !body
                .stmts
                .iter()
                .any(|s| matches!(s, Stmt::LoadGlobalToSharedPredicated { .. }))
        );
        let mut mismatched = selected.operands.clone();
        mismatched.swap(0, 1);
        assert!(selected.matrix.lower_with_producers(&mismatched).is_err());
        Ok(())
    }

    #[test]
    fn escaping_and_reserved_producers_are_not_suppressed() {
        let a = TensorExpr::input("a", vec![2, 32, 32]).cast(ValueDType::BF16);
        let b = TensorExpr::input("b", vec![2, 32, 32]).cast(ValueDType::BF16);
        let x = a.clone() * b;
        let mut g = TensorGraph::<f32>::new();
        let mm = g.add_expr(&x.matmul(a.clone()), false);
        let x = g.inputs(mm)[0];
        let dtypes = value_dtypes(&g);
        assert!(candidate(&g, mm, &dtypes, &HashSet::new(), schedule).is_some());
        assert!(candidate(&g, mm, &dtypes, &HashSet::from([x]), schedule).is_none());
        let n = g.graph.add_node(N::Reshape {
            shape: vec![2, 32, 32],
        });
        g.graph.add_edge(x, n, 0);
        assert!(candidate(&g, mm, &dtypes, &HashSet::new(), schedule).is_none());
    }
}
