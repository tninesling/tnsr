//! Explicit stable SwiGLU training kernels; no automatic graph selection.
//!
//! The backward scalar program is extracted from primitive autodiff, preserving
//! its masks, quotients and gradient accumulation order. It deliberately avoids
//! the algebraically simplified sigmoid derivative. Forward saves only gate/up
//! operands; backward recomputes inexpensive scalar locals in registers.
use anyhow::{Context, Result, ensure};

use crate::graph::{NodeIndex, TensorGraph, TensorGraphNode};
use crate::tensor::{Parameter, Shape};

use super::{F32Pointwise, TileIR, pointwise::extent};

/// A bounded homogeneous-F32 training schedule, independent of reduction policy.
///
/// Forward parameters: `input_0=gate`, `input_1=up`, `output_0=value`.
/// Backward: the same two inputs, `input_2=dvalue`, then `output_0=dgate`
/// and `output_1=dup`. All buffers have `shape` elements in contiguous order.
/// The existing compiler's scalar arithmetic/contraction policy is unchanged.
#[derive(Clone, Debug)]
pub struct SwiGluTraining {
    shape: Shape,
    extent: usize,
    forward: F32Pointwise,
    backward: F32Pointwise,
}

impl SwiGluTraining {
    pub fn new(shape: Shape) -> Result<Self> {
        ensure!(!shape.is_empty(), "SwiGLU shape must be nonempty");
        let extent = extent(&shape)?;
        let gate = Parameter::new(vec![0.0], vec![1]);
        let up = Parameter::new(vec![0.0], vec![1]);
        let gate_id = gate.id();
        let up_id = up.id();
        let graph: TensorGraph<f32> = (crate::tensor::silu(gate) * up).into();
        let output = *graph.toposort().last().context("empty SwiGLU template")?;
        // with_gradients appends its scalar loss seed first. Replace that seed
        // with dvalue, so no extra multiply-by-one enters the actual VJP.
        let seed = NodeIndex::new(graph.graph.node_count());
        let graph = graph.with_gradients(output);
        ensure!(
            matches!(&graph[seed], TensorGraphNode::Constant {data, ..} if data.as_slice() == [1.0]),
            "SwiGLU autodiff seed contract changed"
        );
        let parameter = |target| {
            graph
                .graph
                .node_indices()
                .find(
                    |&n| matches!(graph[n], TensorGraphNode::Parameter { id, .. } if id == target),
                )
                .context("missing SwiGLU input")
        };
        let gate = parameter(gate_id)?;
        let up = parameter(up_id)?;
        let gradients = &graph.gradient_metadata().param_to_grad;
        let gate_gradient = *gradients
            .get(&gate_id)
            .context("missing SwiGLU gate gradient")?;
        let up_gradient = *gradients
            .get(&up_id)
            .context("missing SwiGLU up gradient")?;
        let forward = F32Pointwise::extract(&graph, &[gate, up], &[output])?;
        let backward =
            F32Pointwise::extract(&graph, &[gate, up, seed], &[gate_gradient, up_gradient])?;
        Ok(Self {
            shape,
            extent,
            forward,
            backward,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn extent(&self) -> usize {
        self.extent
    }
    pub fn forward_scalar_operations(&self) -> usize {
        self.forward.operation_count()
    }
    pub fn backward_scalar_operations(&self) -> usize {
        self.backward.operation_count()
    }

    pub fn lower_forward(&self) -> Result<TileIR> {
        self.forward.lower("swiglu_forward", &self.shape)
    }
    pub fn lower_backward(&self) -> Result<TileIR> {
        self.backward.lower("swiglu_backward", &self.shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::TensorExpr;
    use crate::tile::Stmt;
    use crate::{Executor, SimpleExecutor};
    use std::collections::HashMap;

    fn same(a: f32, b: f32) {
        assert!(
            a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
            "{a:?} differs from {b:?}"
        );
    }

    #[test]
    fn swiglu_scalar_vjp_preserves_primitive_order_and_nonfinite_classes() {
        let kernel = SwiGluTraining::new(vec![2, 683]).unwrap();
        let cases = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -104.0,
            -90.0,
            -20.0,
            -1.0,
            -f32::MIN_POSITIVE,
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
            1.0,
            20.0,
            90.0,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ];
        for gate_value in cases {
            for up_value in [-2.0, 0.0, 1.25, f32::INFINITY, f32::NAN] {
                for incoming in [-0.7, 0.0, 2.0, f32::INFINITY, f32::NAN] {
                    let gate = Parameter::new(vec![gate_value], vec![1]);
                    let up = Parameter::new(vec![up_value], vec![1]);
                    let ids = [gate.id(), up.id()];
                    let graph: TensorGraph<f32> = (crate::tensor::silu(gate)
                        * up
                        * TensorExpr::constant(vec![incoming], vec![1]))
                    .into();
                    let loss = *graph.toposort().last().unwrap();
                    let graph = graph.with_gradients(loss);
                    let mut cpu = SimpleExecutor::new();
                    cpu.execute(&graph, HashMap::new()).unwrap();
                    let gradients = cpu.get_gradients(&graph);
                    let actual = kernel.backward.evaluate(&[gate_value, up_value, incoming]);
                    same(actual[0], gradients[&ids[0]][0]);
                    same(actual[1], gradients[&ids[1]][0]);
                    let expected: TensorGraph<f32> =
                        (crate::tensor::silu(TensorExpr::constant(vec![gate_value], vec![1]))
                            * TensorExpr::constant(vec![up_value], vec![1]))
                        .into();
                    same(
                        kernel.forward.evaluate(&[gate_value, up_value])[0],
                        SimpleExecutor::new()
                            .execute(&expected, HashMap::new())
                            .unwrap()[0],
                    );
                }
            }
        }
    }

    #[test]
    fn swiglu_kernel_has_only_operands_and_two_gradient_stores() {
        let kernel = SwiGluTraining::new(vec![4096, 683]).unwrap();
        let forward = kernel.lower_forward().unwrap();
        let backward = kernel.lower_backward().unwrap();
        assert_eq!(forward.params.len(), 3);
        assert_eq!(backward.params.len(), 5);
        assert_eq!(
            backward
                .body
                .stmts
                .iter()
                .filter(|s| matches!(s, Stmt::StoreScalar { .. }))
                .count(),
            2
        );
        assert_eq!(
            backward
                .body
                .stmts
                .iter()
                .filter(|s| matches!(s, Stmt::LoadScalar { .. }))
                .count(),
            3
        );
        assert!(SwiGluTraining::new(vec![]).is_err());
        assert!(SwiGluTraining::new(vec![0, 683]).is_err());
        assert!(SwiGluTraining::new(vec![usize::MAX, 2]).is_err());
    }
}
