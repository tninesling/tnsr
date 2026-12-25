//! Trace one lane so pointwise kernel planning does not allocate full inputs.
use anyhow::{Context, Result, ensure};

use crate::{
    graph::{NodeIndex, TensorGraph, TensorGraphNode as Node, WithGrad},
    tensor::{Parameter, TensorExpr},
};

/// A scalar expression and its vector-Jacobian product, in argument order.
/// Bind the derivative of the result to `incoming` when extracting a backward
/// program. Keeping it as a boundary avoids a multiply by a synthetic seed.
pub struct PointwiseVjp<const N: usize> {
    pub graph: TensorGraph<f32, WithGrad>,
    pub inputs: [NodeIndex; N],
    pub forward: NodeIndex,
    pub incoming: NodeIndex,
    pub gradients: [NodeIndex; N],
}

impl<const N: usize> PointwiseVjp<N> {
    /// Trace the primitive derivative without algebraic simplification. The
    /// caller's lowering policy must independently check casts and storage.
    pub fn trace(expression: impl FnOnce([TensorExpr<f32>; N]) -> TensorExpr<f32>) -> Result<Self> {
        ensure!(N > 0, "a pointwise VJP needs at least one input");
        let parameters: [_; N] = std::array::from_fn(|_| Parameter::new(vec![0.0], vec![1]));
        let ids = parameters.each_ref().map(Parameter::id);
        let mut primal = TensorGraph::new();
        let forward = primal.add_expr(&expression(parameters.map(Into::into)), false);
        let mut inputs = [NodeIndex::end(); N];
        for node in primal.graph.node_indices() {
            let op = &primal[node];
            ensure!(
                op.shape().iter().all(|&n| n == 1),
                "pointwise template must represent one lane"
            );
            match op {
                Node::Parameter { id, .. } => {
                    let i = ids
                        .iter()
                        .position(|x| x == id)
                        .context("unbound parameter")?;
                    inputs[i] = node;
                }
                Node::Unary { .. }
                | Node::Binary { .. }
                | Node::Gt { .. }
                | Node::Mask { .. }
                | Node::Reshape { .. }
                | Node::BroadcastAxis { .. }
                | Node::Constant { .. }
                | Node::Cast { .. } => {}
                _ => anyhow::bail!("unsupported pointwise operation {}", op.name()),
            }
        }
        ensure!(
            !inputs.contains(&NodeIndex::end()),
            "unused pointwise input"
        );
        let incoming = NodeIndex::new(primal.len());
        let graph = primal.with_gradients(forward);
        ensure!(
            matches!(graph.graph.node_weight(incoming), Some(Node::Constant { data, .. }) if data.as_slice() == [1.0]),
            "unexpected autodiff seed"
        );
        let mut gradients = [NodeIndex::end(); N];
        for (gradient, id) in gradients.iter_mut().zip(ids) {
            *gradient = *graph
                .gradient_metadata()
                .param_to_grad
                .get(&id)
                .context("pointwise input has no derivative")?;
        }
        Ok(Self {
            graph,
            inputs,
            forward,
            incoming,
            gradients,
        })
    }
}
