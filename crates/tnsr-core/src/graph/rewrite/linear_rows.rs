//! Shape-local, opt-in row regrouping before differentiation.
use crate::tensor::{BinaryOp, DType, ExprKind, TensorExpr};

pub(super) fn rewrite<D: DType + Default + 'static>(expr: &TensorExpr<D>) -> Option<TensorExpr<D>> {
    let (matrix, bias) = match expr.kind() {
        ExprKind::MatMul { .. } => (expr, None),
        ExprKind::Binary {
            op: BinaryOp::Add,
            a,
            b,
        } => {
            if matches!(a.kind(), ExprKind::MatMul { .. }) {
                (a, Some(b))
            } else if matches!(b.kind(), ExprKind::MatMul { .. }) {
                (b, Some(a))
            } else {
                return None;
            }
        }
        _ => return None,
    };
    if expr.shape() != matrix.shape() {
        return None;
    }
    let ExprKind::MatMul { a, b } = matrix.kind() else {
        return None;
    };
    let shape = a.shape();
    if shape.len() <= 2 || b.shape().len() != 2 || shape.contains(&0) || b.shape().contains(&0) {
        return None;
    }
    let k = *shape.last()?;
    if b.shape()[0] != k {
        return None;
    }
    let n = b.shape()[1];
    let rows = shape[..shape.len() - 1]
        .iter()
        .try_fold(1usize, |v, &d| v.checked_mul(d))?;
    rows.checked_mul(n)?;
    let bias = match bias {
        Some(bias) => Some(shared_bias(bias, n)?),
        None => None,
    };
    let output = a.clone().reshape(vec![rows, k]).matmul(b.clone());
    let output = if let Some(bias) = bias {
        output + bias.broadcast(vec![rows, n])
    } else {
        output
    };
    Some(output.reshape(expr.shape().clone()))
}

fn shared_bias<D: DType + Default + 'static>(
    expr: &TensorExpr<D>,
    n: usize,
) -> Option<TensorExpr<D>> {
    if expr.shape().last() != Some(&n) {
        return None;
    }
    match expr.kind() {
        ExprKind::BroadcastAxis { x, axis } if axis + 1 < expr.shape().len() => shared_bias(x, n),
        ExprKind::Reshape { x }
            if expr
                .shape()
                .iter()
                .try_fold(1usize, |v, &d| v.checked_mul(d))?
                == n =>
        {
            shared_bias(x, n)
        }
        _ if expr
            .shape()
            .iter()
            .try_fold(1usize, |v, &d| v.checked_mul(d))?
            == n =>
        {
            Some(if expr.shape().len() == 1 {
                expr.clone()
            } else {
                expr.clone().reshape(vec![n])
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{RewriteConfig, RewriteNumerics, optimize_expr_with_numerics};
    use super::*;
    use crate::graph::{TensorGraph, TensorGraphNode};

    #[test]
    fn row_specific_bias_batched_weights_and_zero_extents_are_not_regrouped() {
        let x = TensorExpr::<f32>::input("x", vec![2, 4, 3]);
        let w = TensorExpr::input("w", vec![3, 5]);
        let expr = x.clone().matmul(w) + TensorExpr::input("row-bias", vec![2, 4, 5]);
        assert!(rewrite(&expr).is_none());
        assert!(rewrite(&x.matmul(TensorExpr::input("batched-w", vec![2, 3, 5]))).is_none());
        assert!(
            rewrite(
                &TensorExpr::<f32>::input("zero", vec![0, 4, 3])
                    .matmul(TensorExpr::input("w", vec![3, 5]))
            )
            .is_none()
        );
    }

    #[test]
    fn opaque_cast_input_keeps_its_rounding_boundary() {
        let x = TensorExpr::<f32>::input("x", vec![2, 4, 3])
            .cast(crate::tensor::ValueDType::BF16)
            .cast(crate::tensor::ValueDType::F32);
        let expr = x.matmul(TensorExpr::input("w", vec![3, 5]));
        let optimized = optimize_expr_with_numerics(
            &expr,
            RewriteConfig::default(),
            RewriteNumerics::RealAlgebra,
        );
        let graph: TensorGraph<f32> = optimized.into();
        assert_eq!(
            graph
                .graph
                .node_weights()
                .filter(|n| matches!(n, TensorGraphNode::Cast { .. }))
                .count(),
            2
        );
        assert!(
            graph
                .graph
                .node_weights()
                .any(|n| matches!(n,TensorGraphNode::MatMul {shape}if shape==&[8,5]))
        );
    }
}
