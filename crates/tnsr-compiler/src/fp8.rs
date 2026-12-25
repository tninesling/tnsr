//! Opt-in FP8 contraction planning before physical layout and target checks.
//!
//! A training family consists of a rank-two `A @ B`, its surviving vector-
//! Jacobian products, and any checkpoint recomputation of the forward product.
//! Autograd supplies the exact node identities. Never infer the side holding
//! an upstream gradient from a transpose or from a matrix's dimensions.
use anyhow::{Result, ensure};
use std::collections::HashMap;
use tnsr_core::{
    fp8::Fp8Format::{self, E4M3, E5M2},
    graph::{MatMulVjp, NodeIndex, TensorGraph, TensorGraphNode as Node},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Role {
    /// A @ B
    Forward,
    /// dY @ Bᵀ
    InputGradient,
    /// Aᵀ @ dY
    WeightGradient,
}

/// Dimensions and formats in logical graph operand order. The backend
/// materializes views and packs the RHS in transposed physical order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Projection {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lhs: Fp8Format,
    pub rhs: Fp8Format,
    pub role: Role,
}

type Product = (Projection, [NodeIndex; 2]);

fn product<G>(graph: &TensorGraph<f32, G>, node: NodeIndex, role: Role) -> Result<Option<Product>> {
    let Some(Node::MatMul { shape }) = graph.graph.node_weight(node) else {
        return Ok(None);
    };
    let [m, n] = shape.as_slice() else {
        return Ok(None);
    };
    let [a, b] = graph
        .inputs(node)
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected two operands for matmul {node:?}"))?;
    let ([rows, k], [inner, cols]) = (graph[a].shape().as_slice(), graph[b].shape().as_slice())
    else {
        return Ok(None);
    };
    ensure!(
        m == rows && n == cols && k == inner,
        "inconsistent FP8 matmul shapes at {node:?}"
    );
    // K in the three contractions is respectively K, N and M. Require
    // alignment for the whole family even when one derivative was pruned.
    if [*m, *n, *k]
        .into_iter()
        .any(|d| d == 0 || !d.is_multiple_of(32))
        || [(*m, *k), (*k, *n), (*m, *n)].into_iter().any(|(a, b)| {
            a.checked_mul(b)
                .and_then(|n| u32::try_from(n).ok())
                .is_none()
        })
        || [a, b]
            .iter()
            .any(|&input| matches!(graph[input], Node::IndexSource { .. }))
    {
        return Ok(None);
    }
    let (lhs, rhs) = match role {
        Role::Forward => (E4M3, E4M3),
        Role::InputGradient => (E5M2, E4M3),
        Role::WeightGradient => (E4M3, E5M2),
    };
    Ok(Some((
        Projection {
            m: *m,
            n: *n,
            k: *k,
            lhs,
            rhs,
            role,
        },
        [a, b],
    )))
}

fn original<G>(graph: &TensorGraph<f32, G>, node: NodeIndex) -> NodeIndex {
    graph.checkpoint_source(node).unwrap_or(node)
}

fn transpose_of<G>(graph: &TensorGraph<f32, G>, node: NodeIndex, source: NodeIndex) -> bool {
    let transposed = match &graph[node] {
        Node::Transpose { .. } => true,
        Node::Permute { axes, .. } => axes == &[1, 0],
        _ => false,
    };
    transposed && matches!(graph.inputs(node).as_slice(), [x] if original(graph,*x)==source)
}

fn family<G>(
    graph: &TensorGraph<f32, G>,
    vjp: &MatMulVjp,
    copy: Option<NodeIndex>,
    selected: &mut HashMap<NodeIndex, Projection>,
) -> Result<()> {
    let Some((fwd, operands)) = product(graph, vjp.forward, Role::Forward)? else {
        return Ok(());
    };
    if operands != vjp.operands {
        return Ok(());
    }
    if let Some(node) = copy {
        let Some((again, inputs)) = product(graph, node, Role::Forward)? else {
            return Ok(());
        };
        if again != fwd || inputs.map(|n| original(graph, n)) != operands {
            return Ok(());
        }
    }
    let [a, b] = operands;
    let mut live = Vec::with_capacity(2);
    for (node, role) in [
        (vjp.lhs_gradient, Role::InputGradient),
        (vjp.rhs_gradient, Role::WeightGradient),
    ] {
        let Some(node) = node else { continue };
        let Some((projection, [lhs, rhs])) = product(graph, node, role)? else {
            return Ok(());
        };
        let valid = match role {
            Role::InputGradient => {
                lhs == vjp.output_gradient
                    && transpose_of(graph, rhs, b)
                    && [projection.m, projection.n, projection.k] == [fwd.m, fwd.k, fwd.n]
            }
            Role::WeightGradient => {
                rhs == vjp.output_gradient
                    && transpose_of(graph, lhs, a)
                    && [projection.m, projection.n, projection.k] == [fwd.k, fwd.n, fwd.m]
            }
            Role::Forward => unreachable!(),
        };
        if !valid {
            return Ok(());
        }
        live.push((node, projection));
    }
    selected.insert(vjp.forward, fwd);
    if let Some(node) = copy {
        selected.insert(node, fwd);
    }
    selected.extend(live);
    Ok(())
}

/// Choose aligned FP32/BF16 matmuls (including virtual views). Only
/// validated training families qualify on differentiated graphs.
/// A post-autograd rewrite such as split-K invalidates the entire family.
/// Graphs without autograd metadata use the same alignment for forward only.
/// Batched products and atomic bias-fused Linear retain ordinary execution.
pub fn plan<G>(graph: &TensorGraph<f32, G>) -> Result<HashMap<NodeIndex, Projection>> {
    let mut selected = HashMap::new();
    if let Some(vjps) = graph.matmul_vjps() {
        let copies: HashMap<_, _> = graph
            .graph
            .node_indices()
            .filter_map(|node| graph.checkpoint_source(node).map(|source| (source, node)))
            .collect();
        for vjp in vjps {
            family(graph, vjp, copies.get(&vjp.forward).copied(), &mut selected)?;
        }
    } else {
        for node in graph.graph.node_indices() {
            if let Some((projection, _)) = product(graph, node, Role::Forward)? {
                selected.insert(node, projection);
            }
        }
    }
    Ok(selected)
}

mod scaling;
pub use scaling::{OperandMetrics, ScaleState, execute_with_scaling};

mod reference;
pub use reference::{execute, execute_with_indices};

#[cfg(test)]
mod tests;
